import torch.nn as nn
from torchvision import models
from peft import LoraConfig
from .utils.config import LoRAConfig

def get_lora_config(model: nn.Module, lora_cfg: LoRAConfig) -> LoraConfig:
    target_modules_list = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)) and not name.endswith('downsample.0'):
            target_modules_list.append(name)
    return LoraConfig(
        r=lora_cfg.lora_r, lora_alpha=lora_cfg.lora_alpha, lora_dropout=lora_cfg.lora_dropout,
        bias="none", target_modules=target_modules_list
    )

def get_model(model_type: str) -> nn.Module:
    if model_type == "resnet-18":
        model = models.resnet18(num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif model_type == "resnet-50":
        model = models.resnet50(num_classes=100)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model
