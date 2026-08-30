from dataclasses import dataclass
from typing import Any
from .dataclass import LoRAHyperparameters

@dataclass(slots=True)
class LoRATrialState:
    id: int
    hps: LoRAHyperparameters
    checkpoint: Any  # <--- 修改這裡，從 Checkpoint 改成 Any，用來存放 ObjectRef
    iteration: int = 0
    accuracy: float = 0.0
    run_time: float = 0.0
    resource_id: int = -1
    last_worker_id: int | None = None
    consecutive_runs: int = 0
    lora_consecutive_count: int = 0
    was_lora_last_time: bool = False
    use_lora: bool = False
