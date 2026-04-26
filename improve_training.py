"""
Training improvements: LR verification, validation monitoring, better early stopping
"""
import torch
import math
from transformers import get_linear_schedule_with_warmup

def calculate_expected_lr(step, total_steps, warmup_steps, initial_lr):
    """Calculate what LR should be at this step."""
    if step < warmup_steps:
        return initial_lr * (step / warmup_steps)
    else:
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return initial_lr * (1 - progress)

def verify_lr_scheduler(scheduler, step, total_steps, warmup_steps, initial_lr, logger):
    """Verify LR scheduler is working correctly."""
    actual_lr = scheduler.get_last_lr()[0]
    expected_lr = calculate_expected_lr(step, total_steps, warmup_steps, initial_lr)
    
    if abs(actual_lr - expected_lr) > 0.00001:
        logger.warning(
            f"LR Mismatch at step {step}: "
            f"Actual={actual_lr:.8f}, Expected={expected_lr:.8f}, "
            f"Diff={abs(actual_lr - expected_lr):.8f}"
        )
        return False
    return True

def create_validation_split(dataset, val_ratio=0.1, seed=42):
    """Split dataset into train/validation."""
    torch.manual_seed(seed)
    dataset = dataset.shuffle(seed=seed)
    
    val_size = int(len(dataset) * val_ratio)
    train_dataset = dataset.select(range(len(dataset) - val_size))
    val_dataset = dataset.select(range(len(dataset) - val_size, len(dataset)))
    
    return train_dataset, val_dataset

def evaluate_validation_loss(model, val_dataset, tokenizer, device, max_samples=1000):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0
    count = 0
    
    # Sample subset for faster evaluation
    eval_dataset = val_dataset.select(range(min(max_samples, len(val_dataset))))
    
    with torch.no_grad():
        for item in eval_dataset:
            if not item.get("input_ids"):
                continue
                
            input_ids = torch.tensor(item["input_ids"][:1024], dtype=torch.long).unsqueeze(0).to(device)
            labels = input_ids.clone()
            
            outputs = model(input_ids=input_ids, labels=labels)
            total_loss += outputs.loss.item()
            count += 1
            
            if count >= max_samples:
                break
    
    model.train()
    return total_loss / count if count > 0 else float('inf')

def improved_early_stopping(current_score, best_score, patience=2, min_delta=5):
    """
    Improved early stopping logic.
    
    Args:
        current_score: Current evaluation score
        best_score: Best score seen so far
        patience: How many evaluations to wait before stopping
        min_delta: Minimum improvement to reset patience
    
    Returns:
        (should_stop, is_best)
    """
    if current_score > best_score + min_delta:
        return False, True
    elif current_score < best_score - 30:
        return True, False
    else:
        return False, False
