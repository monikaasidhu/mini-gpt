import os
import torch
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = "/workspace"
CACHE_ROOT = os.path.join(BASE_DIR, "hf_cache")
os.makedirs(CACHE_ROOT, exist_ok=True)
# Force set cache environment variables to ensure downloads go to workspace
os.environ["HF_HOME"] = CACHE_ROOT
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHE_ROOT, "datasets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_ROOT, "transformers")
os.environ["TORCH_HOME"] = os.path.join(CACHE_ROOT, "torch")

# Determine environment: 'DEV' (local) or 'PROD' (RunPod)
# Change this variable to switch between environments, or set ENV environment variable.
ENV = os.getenv('ENV', 'DEV')

class Config:
    """Base Configuration"""
    PROJECT_NAME = "empire79-self-chatgpt"
    SEED = 42
    
    # Tokenizer
    VOCAB_SIZE = 50257  # GPT-2 tokenizer vocab size
    MAX_POSITION_EMBEDDINGS = 1024
    
    # Paths
    DATA_PATH = "/workspace/data"
    LOG_FILE = "./logs/training/training.log"
    
class DevConfig(Config):
    """Local Development Configuration (RTX 3050 - 4GB VRAM)
    
    Model: ~30M parameters (fits in 4GB VRAM with gradients)
    - 6 layers, 384 hidden size, 6 attention heads
    """
    MODE = "DEV"
    DEBUG = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Model Architecture - UPGRADED to GPT-2 Small (~124M params)
    # Fits in 4GB VRAM with Batch Size 1
    N_LAYER = 12
    N_HEAD = 12
    N_EMBD = 768  # Standard GPT-2 Small size
    DROPOUT = 0.1
    
    # Training Hyperparameters
    BATCH_SIZE = 1  # Minimal batch to fix Page File OOM (Error 1455)
    GRADIENT_ACCUMULATION_STEPS = 32  # Effective batch = 32
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 0.01
    MAX_STEPS = 100000  # Extended to 100k steps for better convergence
    WARMUP_STEPS = 2000
    
    # Logging and Saving
    LOGGING_STEPS = 100
    SAVE_STEPS = 1000  # Save less frequently to save disk space
    EVAL_STEPS = 2500
    
    # Data
    USE_TINY_DATASET = True
    MAX_SEQ_LENGTH = 512  # Shorter sequences for memory
    
    # Output
    OUTPUT_DIR = "/workspace/results_pretrain"
    LOG_FILE = "/workspace/logs/pretraining.log"

class ProdConfig(Config):
    """Production Configuration (RunPod/Local RTX 3090/4090 - 24GB VRAM)
    
    Model: ~355M parameters (GPT-2 Medium equivalent)
    - 24 layers, 1024 hidden size, 16 attention heads
    - Fits in 24GB VRAM with Batch Size ~4-6
    """
    MODE = "PROD"
    DEBUG = False
    DEVICE = "cuda"
    
    # Model Architecture - GPT-2 Medium (355M params)
    N_LAYER = 24
    N_HEAD = 16
    N_EMBD = 1024
    DROPOUT = 0.1
    
    # Training Hyperparameters
    BATCH_SIZE = 4            # Reduced to fit 355M model in 24GB
    GRADIENT_ACCUMULATION_STEPS = 16  # Effective batch = 64
    LEARNING_RATE = 2.5e-4
    WEIGHT_DECAY = 0.01
    MAX_STEPS = 75000         # 355M model takes slightly less steps to converge data-wise
    WARMUP_STEPS = 1000
    
    # Logging and Saving
    LOGGING_STEPS = 50
    SAVE_STEPS = 2000
    EVAL_STEPS = 5000
    
    # Data
    USE_TINY_DATASET = False
    MAX_SEQ_LENGTH = 1024
    
    # Output - Persistent volume on RunPod
    OUTPUT_DIR = "/workspace/results_pretrain"
    LOG_FILE = "/workspace/logs/pretraining.log"

class ProdLargeConfig(Config):
    """Production Large Configuration (RunPod A6000/A100 - 48GB+ VRAM)
    
    Model: ~355M parameters (GPT-2 Medium equivalent)
    - 24 layers, 1024 hidden size, 16 attention heads
    """
    MODE = "PROD_LARGE"
    DEBUG = False
    DEVICE = "cuda"
    
    # Model Architecture - GPT-2 Medium (355M params)
    N_LAYER = 24
    N_HEAD = 16
    N_EMBD = 1024
    DROPOUT = 0.1
    
    # Training Hyperparameters
    BATCH_SIZE = 8
    GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch = 64
    LEARNING_RATE = 2e-4
    WEIGHT_DECAY = 0.01
    MAX_STEPS = 100000
    WARMUP_STEPS = 2000
    
    # Logging and Saving
    LOGGING_STEPS = 100
    SAVE_STEPS = 2000
    EVAL_STEPS = 2000
    
    # Data
    USE_TINY_DATASET = False
    MAX_SEQ_LENGTH = 1024
    
    # Output
    OUTPUT_DIR = "/workspace/results_pretrain_large"
    LOG_FILE = "/workspace/logs/pretraining_large.log"

def get_config():
    if ENV.upper() == 'PROD':
        return ProdConfig()
    elif ENV.upper() == 'PROD_LARGE':
        return ProdLargeConfig()
    return DevConfig()

# Export current config instance
current_config = get_config()

