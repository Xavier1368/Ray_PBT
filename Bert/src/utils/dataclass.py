from dataclasses import dataclass, field
from typing import Any
import torch

def _move_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor): return obj.cpu()
    if isinstance(obj, dict): return {k: _move_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return type(obj)(_move_to_cpu(item) for item in obj)
    return obj

@dataclass(slots=True)
class LoRAHyperparameters:
    lr_full: float
    lr_lora: float
    momentum: float
    weight_decay: float
    batch_size: int
    lora_r: int
    model_type: str

    def get_current_lr(self, use_lora: bool) -> float:
        return self.lr_lora if use_lora else self.lr_full

@dataclass(slots=True)
class Checkpoint:
    model_state_dict: dict[str, Any] = field(default_factory=dict)
    optimizer_state_dict: dict[str, Any] = field(default_factory=dict)
    lora_r: int = 0
    use_lora: bool = False

    def is_empty(self) -> bool:
        return not self.model_state_dict and not self.optimizer_state_dict
