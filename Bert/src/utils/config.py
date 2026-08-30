import tomllib
from dataclasses import dataclass, field
from typing import Self
from pathlib import Path

# --- Constants ---
# BATCH_SIZE_OPTIONS = [32, 64, 128, 256, 512]
TRIAL_COMPLETED = -2

@dataclass
class LoRAConfig:
    model_type: str = "resnet-18"
    hyper_num: int = 40
    stop_iterations: int = 30
    stop_acc: float = 1.0
    interval_check: int = 2
    interval_report: int = 30
    head_node_ip: str = "YOUR_HEAD_NODE_IP"
    dataset_path: Path = Path("~/Documents/workspace/tune_population_based/data").expanduser()
    log_path: Path = Path("LoRA_PBT_logs")
    
    # ======== 【新增：接收 TOML 的 Batch Size 選項】 ========
    batch_size_options: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512])
    # ========================================================
    
    # LoRA
    lora_switch: bool = True  # 新增預設值
    lora_r: int = 8
    lora_r_options: list[int] = field(default_factory=lambda: [4, 8, 16])
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora_iteration_lag: int = 3
    lora_acc_threshold_ratio: float = 0.85
    
    # Scheduler
    late_stage_threshold: float = 0.05
    lag_ratio_threshold: float = 0.3
    consecutive_run_limit: int = 4
    # ======== [新增這行] ========
    lora_disable_threshold: float = 0.6
    accelerate_threshold: float = 0.5  # 新增加速門檻參數，當準確率達到這個值且領先比達標時，加速升級
    
    # PBT
    mutation_rate: float = 0.2
    quantile_fraction: float = 0.25

    @classmethod
    def from_toml(cls, path: str | Path) -> Self:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        
        gen = data.get("general", {})
        lora = data.get("lora", {})
        sch = data.get("scheduler", {})
        pbt = data.get("pbt", {})
        
        return cls(
            model_type=gen.get("model_type", "resnet-18"),
            hyper_num=gen.get("hyper_num", 40),
            stop_iterations=gen.get("stop_iterations", 30),
            stop_acc=gen.get("stop_acc", 1.0),
            interval_check=gen.get("interval_check", 2),
            interval_report=gen.get("interval_report", 30),
            head_node_ip=gen.get("head_node_ip", "YOUR_HEAD_NODE_IP"),
            dataset_path=Path(gen.get("dataset_path", "~/Documents/workspace/tune_population_based/data")).expanduser(),
            log_path=Path(gen.get("log_path", "LoRA_PBT_logs")),
            batch_size_options=gen.get("batch_size_options", [32, 64, 128, 256, 512]),
            
            lora_switch=lora.get("lora_switch", True),
            lora_r=lora.get("r", 8),
            lora_r_options=lora.get("r_options", [4, 8, 16]),
            lora_alpha=lora.get("alpha", 16),
            lora_dropout=lora.get("dropout", 0.1),
            lora_iteration_lag=lora.get("iteration_lag", 3),
            lora_acc_threshold_ratio=lora.get("acc_threshold_ratio", 0.85),
            accelerate_threshold=sch.get("accelerate_threshold", 0.5),
            
            late_stage_threshold=sch.get("late_stage_threshold", 0.05),
            lag_ratio_threshold=sch.get("lag_ratio_threshold", 0.3),
            consecutive_run_limit=sch.get("consecutive_run_limit", 4),
            lora_disable_threshold=sch.get("lora_disable_threshold", 0.6),
            
            mutation_rate=pbt.get("mutation_rate", 0.2),
            quantile_fraction=pbt.get("quantile_fraction", 0.25)
        )
