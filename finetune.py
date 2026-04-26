"""
Attempt 2: Curriculum Learning in a self-contained folder.
Everything (data, logs, results) is managed under /workspace/attempt2.
"""
import os
import sys
import logging
import random
import math
import signal
import json
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    GPT2LMHeadModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from tqdm import tqdm

# Add current dir to path to import local config/eval
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import current_config, ENV
from gemini_eval import GeminiEvaluator, EVAL_PROMPTS

class Attempt2Config:
    def __init__(self, base_config):
        self.MODE = "FINETUNE_ATTEMPT2"
        self.DEVICE = base_config.DEVICE
        self.SEED = base_config.SEED
        
        # ROOT of this attempt
        self.ROOT = "/workspace/attempt2"
        
        # Paths
        self.PRETRAINED_MODEL_PATH = "/workspace/attempt2/results_pretrain/best_model"
        self.DATA_BASICS = os.path.join(self.ROOT, "data/data_basics")
        self.DATA_ADVANCED = os.path.join(self.ROOT, "data/data_advanced")
        self.OUTPUT_DIR = os.path.join(self.ROOT, "results")
        self.LOG_FILE = os.path.join(self.ROOT, "logs/finetune.log")
        
        # Stage 1: Basics (Instruction format, simple tasks)
        self.STAGE1_STEPS = 5000
        self.STAGE1_LR = 8e-6 # Slightly lower for stability
        
        # Stage 2: Advanced (Complex reasoning)
        self.STAGE2_STEPS = 15000
        self.STAGE2_LR = 4e-6
        
        # Shared
        self.BATCH_SIZE = 4
        self.GRADIENT_ACCUMULATION_STEPS = 8 
        self.MAX_SEQ_LENGTH = 1024
        self.WEIGHT_DECAY = 0.1 
        self.WARMUP_STEPS = 800 # Longer warmup for smooth start
        self.LOGGING_STEPS = 50
        self.SAVE_STEPS = 1000
        self.EVAL_STEPS = 1000

def setup_logging(log_file: str):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def collate_fn(batch, tokenizer, max_length):
    texts = [item["text"] for item in batch if item.get("text")]
    if not texts: return None
    encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
    labels = encodings["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {"input_ids": encodings["input_ids"], "attention_mask": encodings["attention_mask"], "labels": labels}

def run_eval(model, tokenizer, device, config, step, logger, best_score):
    logger.info(f"Running evaluation at step {step}...")
    try:
        evaluator = GeminiEvaluator()
        model.eval()
        eval_results = []
        for prompt in EVAL_PROMPTS:
            formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
            inputs = tokenizer(formatted_prompt, return_tensors='pt').to(device)
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=150,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    repetition_penalty=1.1,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
            input_length = inputs.input_ids.shape[1]
            response_text = tokenizer.decode(generated_ids[0][input_length:], skip_special_tokens=True).strip()
            eval_results.append((prompt, response_text))
        
        score_data = evaluator.evaluate_model_outputs(eval_results)
        current_score = score_data.get('total_score_out_of_100', 0)
        
        test_dir = os.path.join(config.OUTPUT_DIR, "test")
        os.makedirs(test_dir, exist_ok=True)
        eval_file = os.path.join(test_dir, f"evaluation_{step}.md")
        with open(eval_file, "w", encoding="utf-8") as f:
            f.write(f"# Attempt 2 Evaluation (Step {step})\n")
            f.write(f"**Score:** {current_score}/100\n**Summary:** {score_data.get('summary', 'N/A')}\n\n")
            for q, a in eval_results:
                f.write(f"### Q: {q}\n**A:** {a}\n\n")
        
        logger.info(f"Step {step} Evaluation Score: {current_score}/100")
        if current_score > best_score:
            logger.info(f"🎉 New Best Score: {current_score} (was {best_score})")
            best_dir = os.path.join(config.OUTPUT_DIR, "best_model")
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            return current_score
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
    model.train()
    return best_score

def train_phase(model, tokenizer, dataloader, optimizer, scheduler, scaler, config, logger, start_step, target_steps, device, best_score, phase_name):
    logger.info(f"Starting Phase: {phase_name} ({start_step} to {target_steps} steps)")
    model.train()
    total_loss = 0
    global_step = start_step
    
    stop_training = False
    def signal_handler(sig, frame):
        nonlocal stop_training
        logger.info("Interrupt received! Stopping phase gracefully...")
        stop_training = True
    signal.signal(signal.SIGINT, signal_handler)

    progress_bar = tqdm(total=target_steps, initial=start_step, desc=f"FT {phase_name}", ncols=100)
    
    while global_step < target_steps and not stop_training:
        for batch in dataloader:
            if global_step >= target_steps or stop_training: break
            if batch is None: continue
            
            input_ids, attention_mask, labels = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss / config.GRADIENT_ACCUMULATION_STEPS
            
            total_loss += loss.item()
            scaler.scale(loss).backward()
            
            if (global_step + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            
            global_step += 1
            if global_step % 10 == 0: progress_bar.update(10)
            
            if global_step % config.LOGGING_STEPS == 0:
                avg_loss = total_loss / config.LOGGING_STEPS
                ppl = math.exp(min(avg_loss * config.GRADIENT_ACCUMULATION_STEPS, 100))
                logger.info(f"Step {global_step} | Loss: {avg_loss:.4f} | PPL: {ppl:.2f} | LR: {scheduler.get_last_lr()[0]:.2e}")
                total_loss = 0
            
            if global_step % config.SAVE_STEPS == 0:
                cp_dir = os.path.join(config.OUTPUT_DIR, f"checkpoint-{global_step}")
                os.makedirs(cp_dir, exist_ok=True)
                model.save_pretrained(cp_dir)
                tokenizer.save_pretrained(cp_dir)
                logger.info(f"Saved checkpoint to {cp_dir}")
                
            if global_step % config.EVAL_STEPS == 0:
                best_score = run_eval(model, tokenizer, device, config, global_step, logger, best_score)
                
    progress_bar.close()
    return global_step, best_score

def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    config = Attempt2Config(current_config)
    logger = setup_logging(config.LOG_FILE)
    set_seed(config.SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    logger.info("Loading tokenizer and base model...")
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_MODEL_PATH)
    tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(config.PRETRAINED_MODEL_PATH).cuda()
    device = torch.device("cuda")
    scaler = torch.amp.GradScaler('cuda')
    
    best_score = 0
    
    # Phase 1: Basics
    logger.info(f"Loading basics dataset from {config.DATA_BASICS}")
    basics_ds = load_from_disk(config.DATA_BASICS)
    basics_loader = DataLoader(basics_ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer, config.MAX_SEQ_LENGTH))
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.STAGE1_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config.WARMUP_STEPS, num_training_steps=config.STAGE1_STEPS)
    
    step, best_score = train_phase(model, tokenizer, basics_loader, optimizer, scheduler, scaler, config, logger, 0, config.STAGE1_STEPS, device, best_score, "Basics")
    
    # Phase 2: Advanced
    logger.info(f"Loading advanced dataset from {config.DATA_ADVANCED}")
    advanced_ds = load_from_disk(config.DATA_ADVANCED)
    advanced_loader = DataLoader(advanced_ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_fn(b, tokenizer, config.MAX_SEQ_LENGTH))
    
    # Reset optimizer with lower LR for advanced phase
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.STAGE2_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config.WARMUP_STEPS, num_training_steps=config.STAGE2_STEPS)
    
    step, best_score = train_phase(model, tokenizer, advanced_loader, optimizer, scheduler, scaler, config, logger, step, step + config.STAGE2_STEPS, device, best_score, "Advanced")
    
    logger.info(f"Curriculum training complete! Best score: {best_score}")

if __name__ == "__main__":
    main()
