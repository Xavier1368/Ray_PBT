import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

def train_one_epoch(model: nn.Module, optimizer: optim.Optimizer, loader: DataLoader, device: torch.device, epochs_to_train: int) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss().to(device)
    total_loss, total_size = 0.0, 0
    
    for _ in range(epochs_to_train):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * inputs.size(0)
            total_size += inputs.size(0)
            
    return total_loss / total_size if total_size > 0 else 0.0

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_correct, total_size = 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(targets).sum().item()
            total_size += inputs.size(0)
    return total_correct / total_size if total_size > 0 else 0.0
