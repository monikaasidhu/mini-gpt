
import os
import sys
import random
import multiprocessing
import torch
from datasets import load_dataset, load_from_disk, concatenate_datasets, Dataset, IterableDataset
from transformers import AutoTokenizer
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

RAW_DATA_PATH = "/workspace/data/raw"
OUTPUT_DIR = "data/pretrain_3stage"
LOG_DIR = "logs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def get_env_limit(var_name, default=None):
    val = os.getenv(var_name)
    if val:
        try:
            val = int(val)
            return val if val > 0 else None
        except ValueError:
            pass
    return default

def tokenize_and_save(datasets_dict, output_path, total_samples=None, num_proc=8):
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    
    subsets = []
    
    if total_samples and len(datasets_dict) > 0:
        samples_per_ds = total_samples // len(datasets_dict)
    else:
        samples_per_ds = None
    
    for name, ds in datasets_dict.items():
        print(f"  [{os.path.basename(output_path)}] Processing {name} ({'streaming' if not hasattr(ds, '__len__') else len(ds)})...")
        
        if samples_per_ds is not None:
             if hasattr(ds, "__len__") and len(ds) > samples_per_ds:
                ds = ds.select(random.sample(range(len(ds)), samples_per_ds))
             elif not hasattr(ds, "__len__"):
                ds = ds.take(samples_per_ds)

        def format_fn(x):
            # Universal normalizer
            if "text" in x: return {"text": x["text"]}
            if "instruction" in x: return {"text": f"Question: {x['instruction']}\nAnswer: {x.get('output', x.get('response', ''))}"}
            if "question" in x: return {"text": f"Question: {x['question']}\nAnswer: {x.get('answer', '')}"}
            if "problem" in x: return {"text": x["problem"]}
            return {"text": str(next(iter(x.values())))}

        is_streaming = not hasattr(ds, "__len__")
        map_kwargs = {"num_proc": num_proc} if not is_streaming else {}
        
        ds = ds.map(format_fn, remove_columns=ds.column_names if hasattr(ds, "column_names") else None, **map_kwargs)
        
        def tokenize_fn(examples):
            return tokenizer(examples["text"], truncation=True, max_length=1024)
        
        map_kwargs_tok = map_kwargs.copy()
        if not is_streaming:
            map_kwargs_tok["desc"] = f"Tokenizing {name}"
        
        tokenized = ds.map(tokenize_fn, batched=True, remove_columns=["text"], **map_kwargs_tok)
        if isinstance(tokenized, IterableDataset):
            def gen():
                yield from tokenized
            tokenized = Dataset.from_generator(gen)
            
        subsets.append(tokenized)
    
    print(f"  [{os.path.basename(output_path)}] Interleaving and Shuffling...")
    combined = concatenate_datasets(subsets).shuffle(seed=42)
    combined.save_to_disk(output_path)
    
    print(f"  [VERIFY] Samples from {os.path.basename(output_path)}:")
    for i in range(min(3, len(combined))):
        ids = combined[i]["input_ids"]
        text = tokenizer.decode(ids)
        print(f"    Sample {i+1}: {text[:100]}...")
    print(f"  [DONE] Saved to {output_path}")

def load_data_safe(local_path, hf_name, hf_config=None, hf_split="train", stream=False):
    if os.path.exists(local_path):
        return load_from_disk(local_path)
    else:
        print(f"  - Local not found. Downloading HF: {hf_name}")
        return load_dataset(hf_name, hf_config, split=hf_split, streaming=stream)

def prepare_stage1():
    print("--- Starting Phase 1: Literacy ---")
    el = get_env_limit("SAMPLES_ENGLISH", None)
    il = get_env_limit("SAMPLES_INSTRUCT", None)
    # If both are None, pass None to tokenize_and_save to signal "Full"
    total = (el + il) if (el is not None and il is not None) else None
    
    stage1_ds = {
        "english": load_data_safe(os.path.join(RAW_DATA_PATH, "english_full"), "wikitext", "wikitext-2-raw-v1"),
        "instruct": load_data_safe(os.path.join(RAW_DATA_PATH, "instruct_full"), "tatsu-lab/alpaca")
    }
    tokenize_and_save(stage1_ds, os.path.join(OUTPUT_DIR, "p1_literacy"), total_samples=total)

def prepare_stage2():
    print("--- Starting Phase 2: Knowledge ---")
    wl = get_env_limit("SAMPLES_WIKIPEDIA", None)
    wiki = load_data_safe(os.path.join(RAW_DATA_PATH, "wikipedia_full"), "wikitext", "wikitext-103-raw-v1", stream=(wl is not None and wl < 5000))
    if hasattr(wiki, "keys") and "train" in wiki: wiki = wiki["train"]
    tokenize_and_save({"wikipedia": wiki}, os.path.join(OUTPUT_DIR, "p2_knowledge"), total_samples=wl)

def prepare_stage3():
    print("--- Starting Phase 3: Reasoning ---")
    ml = get_env_limit("SAMPLES_MATH", None)
    rl = get_env_limit("SAMPLES_REASONING", None)
    ll = get_env_limit("SAMPLES_LOGIC", None)
    
    total = (ml + rl + ll) if (ml is not None and rl is not None and ll is not None) else None

    stage3_ds = {
        "math": load_data_safe(os.path.join(RAW_DATA_PATH, "math_full"), "gsm8k", "main"),
        "reasoning": load_data_safe(os.path.join(RAW_DATA_PATH, "reasoning_full"), "yahma/alpaca-cleaned"), 
        "logic": load_data_safe(os.path.join(RAW_DATA_PATH, "logic_full"), "tau/commonsense_qa")
    }
    tokenize_and_save(stage3_ds, os.path.join(OUTPUT_DIR, "p3_reasoning"), total_samples=total)

def main():
    prepare_stage1()
    prepare_stage2()
    prepare_stage3()
    print("\n[SUCCESS] All 3 stages are prepared.")

if __name__ == "__main__":
    main()
