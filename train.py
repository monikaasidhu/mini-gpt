"""
Attempt 2: Pre-training from Scratch with 3-Stage Curriculum Learning.
1. Literacy (English) -> 2. Knowledge (Wikipedia) -> 3. Reasoning (Math/Logic)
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
    GPT2Config,
    GPT2LMHeadModel,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from tqdm import tqdm

# Local imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import current_config, ENV
from gemini_eval import GeminiEvaluator, EVAL_PROMPTS

class PretrainCurriculumConfig:
    def __init__(self, base_config):
        self.MODE = "PRETRAIN_3STAGE"
        self.DEVICE = base_config.DEVICE
        self.SEED = base_config.SEED
        
        # ROOT - Use current directoy or what base_config says
        # Overriding /workspace for local compatibility
        self.ROOT = "."
        
        # Paths - 3 Stage Data
        self.DATA_LITERACY = os.path.join(self.ROOT, "data/pretrain_3stage/p1_literacy")
        self.DATA_KNOWLEDGE = os.path.join(self.ROOT, "data/pretrain_3stage/p2_knowledge")
        self.DATA_REASONING = os.path.join(self.ROOT, "data/pretrain_3stage/p3_reasoning")
        
        self.OUTPUT_DIR = os.path.join(self.ROOT, "results_pretrain")
        self.LOG_FILE = os.path.join(self.ROOT, "logs/pretraining.log")
        
        # Architecture - Dynamically load from current_config (Dev or Prod)
        self.VOCAB_SIZE = base_config.VOCAB_SIZE
        self.MAX_POSITION_EMBEDDINGS = base_config.MAX_POSITION_EMBEDDINGS
        self.N_EMBD = base_config.N_EMBD
        self.N_LAYER = base_config.N_LAYER
        self.N_HEAD = base_config.N_HEAD
        self.DROPOUT = base_config.DROPOUT
        
        # Hyperparameters
        self.BATCH_SIZE = base_config.BATCH_SIZE
        self.GRADIENT_ACCUMULATION_STEPS = base_config.GRADIENT_ACCUMULATION_STEPS
        self.MAX_SEQ_LENGTH = base_config.MAX_SEQ_LENGTH
        self.WEIGHT_DECAY = base_config.WEIGHT_DECAY
        
        # Training schedule - 3 Stages
        # Split base_config.MAX_STEPS into 3 parts
        base_steps = base_config.MAX_STEPS // 3
        self.STAGE1_STEPS = base_steps
        self.STAGE2_STEPS = base_steps
        self.STAGE3_STEPS = base_steps
        self.TOTAL_STEPS = self.STAGE1_STEPS + self.STAGE2_STEPS + self.STAGE3_STEPS
        
        self.MAX_LR = base_config.LEARNING_RATE
        self.WARMUP_STEPS = base_config.WARMUP_STEPS
        
        self.LOGGING_STEPS = base_config.LOGGING_STEPS
        self.SAVE_STEPS = base_config.SAVE_STEPS
        self.EVAL_STEPS = base_config.EVAL_STEPS
        self.MAX_CHECKPOINTS = 3 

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

def create_model(config):
    model_config = GPT2Config(
        vocab_size=config.VOCAB_SIZE,
        n_positions=config.MAX_POSITION_EMBEDDINGS,
        n_embd=config.N_EMBD,
        n_layer=config.N_LAYER,
        n_head=config.N_HEAD,
        resid_pdrop=config.DROPOUT,
        embd_pdrop=config.DROPOUT,
        attn_pdrop=config.DROPOUT,
    )
    model = GPT2LMHeadModel(model_config)
    return model

# Regular function instead of lambda for pickling compliance
class Collator:
    def __init__(self, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch):
        input_ids = [torch.tensor(item["input_ids"][:self.max_length], dtype=torch.long) for item in batch if item.get("input_ids")]
        if not input_ids: return None
        padded = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id).long()
        attention_mask = (padded != self.tokenizer.pad_token_id).long()
        labels = padded.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": padded, "attention_mask": attention_mask, "labels": labels}

LITERACY_PROMPTS = [
    "The sky is",
    "Once upon a time, there was a",
    "Hello, my name is",
    "Water is made of",
]

KNOWLEDGE_PROMPTS = [
    "The capital of France is",
    "The theory of relativity states that",
    "Who was Albert Einstein?",
    "What is photosynthesis?",
]

REASONING_PROMPTS = [
    "Solve: If x + 5 = 10, then x =",
    "Explain why the sky is blue:",
    "To bake a cake, you need to",
    "Logic: If all men are mortal and Socrates is a man, then",
]

def run_inference_eval(model, tokenizer, device, prompts, logger, step):
    logger.info(f"--- Inference Evaluation at Step {step} ---")
    model.eval()
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
        generated = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        logger.info(f"  Q: {prompt}")
        logger.info(f"  A: {generated[:150]}...")
    model.train()

def train_phase(model, tokenizer, dataloader, optimizer, scheduler, scaler, config, logger, start_step, target_steps, device, phase_name):
    logger.info(f"Starting Phase: {phase_name} ({start_step} to {target_steps} steps)")
    model.train()
    total_loss = 0
    global_step = start_step
    
    if phase_name == "Literacy": eval_prompts = LITERACY_PROMPTS
    elif phase_name == "Knowledge": eval_prompts = KNOWLEDGE_PROMPTS
    else: eval_prompts = REASONING_PROMPTS
    
    stop_training = False
    def signal_handler(sig, frame):
        nonlocal stop_training
        logger.info("Interrupt received! Stopping phase gracefully...")
        stop_training = True
    
    # Check if we can set signal (fails on some Windows/Multi environments)
    try:
        signal.signal(signal.SIGINT, signal_handler)
    except:
        pass

    progress_bar = tqdm(total=target_steps, initial=start_step, desc=f"PT {phase_name}", ncols=100)
    
    while global_step < target_steps and not stop_training:
        for batch in dataloader:
            if global_step >= target_steps or stop_training: break
            if batch is None: continue
            
            input_ids, attention_mask, labels = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
            
            # Using torch.amp for broader compatibility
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

                try:
                    checkpoints = sorted([d for d in os.listdir(config.OUTPUT_DIR) if d.startswith("checkpoint-")], 
                                        key=lambda x: int(x.split("-")[1]))
                    if len(checkpoints) > config.MAX_CHECKPOINTS:
                        for old_cp in checkpoints[:-config.MAX_CHECKPOINTS]:
                            old_cp_path = os.path.join(config.OUTPUT_DIR, old_cp)
                            import shutil
                            shutil.rmtree(old_cp_path)
                            logger.info(f"Deleted old checkpoint: {old_cp_path}")
                except Exception as e:
                    logger.warning(f"Could not clean up checkpoints: {e}")
            
            if global_step % config.EVAL_STEPS == 0:
                run_inference_eval(model, tokenizer, device, eval_prompts, logger, global_step)
                
    progress_bar.close()
    return global_step

def main():
    # Performance hint
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    config = PretrainCurriculumConfig(current_config)
    logger = setup_logging(config.LOG_FILE)
    set_seed(config.SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    logger.info(f"Starting Curriculum Pre-training (ENV: {ENV})")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(config).to(device)
    scaler = torch.amp.GradScaler('cuda')
    
    start_step = 0
    if os.path.exists(config.OUTPUT_DIR):
        checkpoints = sorted([d for d in os.listdir(config.OUTPUT_DIR) if d.startswith("checkpoint-")], key=lambda x: int(x.split("-")[1]))
        if checkpoints:
            latest = checkpoints[-1]
            resume_path = os.path.join(config.OUTPUT_DIR, latest)
            logger.info(f"Resuming from {resume_path}")
            model = GPT2LMHeadModel.from_pretrained(resume_path).to(device)
            start_step = int(latest.split("-")[1])

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.MAX_LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=config.WARMUP_STEPS, num_training_steps=config.TOTAL_STEPS)
    
    if start_step > 0:
        for _ in range(start_step): scheduler.step()
        logger.info(f"Resumed at Step {start_step} / LR: {scheduler.get_last_lr()[0]:.2e}")
    
    collator = Collator(tokenizer, config.MAX_SEQ_LENGTH)
    
    # Use num_workers=0 for local testing to avoid Windows multiprocessing issues
    num_workers = 0 if device.type == "cpu" or os.name == "nt" else 4
    
    # 1. LITERACY
    if start_step < config.STAGE1_STEPS:
        ds = load_from_disk(config.DATA_LITERACY)
        loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collator, num_workers=num_workers, pin_memory=True if device.type == "cuda" else False)
        start_step = train_phase(model, tokenizer, loader, optimizer, scheduler, scaler, config, logger, start_step, config.STAGE1_STEPS, device, "Literacy")

    # 2. KNOWLEDGE
    if start_step < (config.STAGE1_STEPS + config.STAGE2_STEPS):
        ds = load_from_disk(config.DATA_KNOWLEDGE)
        loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collator, num_workers=num_workers, pin_memory=True if device.type == "cuda" else False)
        start_step = train_phase(model, tokenizer, loader, optimizer, scheduler, scaler, config, logger, start_step, config.STAGE1_STEPS + config.STAGE2_STEPS, device, "Knowledge")

    # 3. REASONING
    if start_step < config.TOTAL_STEPS:
        ds = load_from_disk(config.DATA_REASONING)
        loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=collator, num_workers=num_workers, pin_memory=True if device.type == "cuda" else False)
        start_step = train_phase(model, tokenizer, loader, optimizer, scheduler, scaler, config, logger, start_step, config.TOTAL_STEPS, device, "Reasoning")

    logger.info("3-Stage Pre-training complete!")
    final_dir = os.path.join(config.OUTPUT_DIR, "best_model")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"Final model saved to {final_dir}")

if __name__ == "__main__":
    main()
