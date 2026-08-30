import torch.nn as nn
from transformers import AutoConfig, AutoModelForSequenceClassification
from peft import LoraConfig
from .utils.config import LoRAConfig

def get_lora_config(model: nn.Module, lora_cfg: LoRAConfig, rank: int | None = None) -> LoraConfig:
    # 針對 MobileBERT，將 LoRA 應用於 Attention 與 Dense 層
    target_modules_list = ["query", "key", "value", "dense"]
    r_val = rank if rank is not None else lora_cfg.lora_r
    return LoraConfig(
        r=r_val, lora_alpha=lora_cfg.lora_alpha, lora_dropout=lora_cfg.lora_dropout,
        bias="none", target_modules=target_modules_list, task_type="SEQ_CLS"
    )

def get_model(model_type: str) -> nn.Module:
    if model_type == "mobilebert":
        model_name: str = "google/mobilebert-uncased" #
        num_labels: int = 2 # SST-2 是二分類任務
        # num_labels: int = 3 # MNLI 是三分類任務

        # 完全依照參考程式碼的寫法：先載入 config，再載入 model
        config = AutoConfig.from_pretrained(model_name, num_labels=num_labels) #
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            config=config,
        ) #
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    return model