import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# src/tasks.py

def train_iterations(model: nn.Module, optimizer: optim.Optimizer, loader: DataLoader, device: torch.device, iterations_to_train: int) -> float:
    model.train()
    
    # 使用 iterator 確保只跑指定數量的 iteration
    # 這裡我們使用 iter(loader) 配合 try-except 來處理 dataset 結束的情況
    loader_iter = iter(loader)
    
    total_loss, total_size = 0.0, 0
    for _ in range(iterations_to_train):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        
        # BERT 模型通常直接返回 loss
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        batch_size = batch["labels"].size(0)
        total_loss += loss.item() * batch_size
        total_size += batch_size
            
    return total_loss / total_size if total_size > 0 else 0.0

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_correct, total_size = 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            
            _, predicted = logits.max(1)
            batch_size = batch["labels"].size(0)
            
            total_correct += predicted.eq(batch["labels"]).sum().item()
            total_size += batch_size
            
    return total_correct / total_size if total_size > 0 else 0.0