import argparse
import json
import time
import ray
from pathlib import Path
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer

from src.utils.config import LoRAConfig
from src.trial_manager import LoRATrialManager
from src.worker import LoRAWorker
from src.reporter import reporter


from datasets import load_dataset
from transformers import AutoTokenizer
from pathlib import Path

def prepare_data_on_head_node(cfg):
    """在主節點預先處理資料，避免 Worker 重複勞動"""
    # 定義儲存路徑：例如 ./data/tokenized_sst2
    tokenized_path = Path(cfg.dataset_path) / "tokenized_sst2"
    
    # 檢查是否已經存在處理過的資料
    if tokenized_path.exists():
        print(f"✅ 發現預處理資料：{tokenized_path}，跳過 Tokenization。")
        return
    
    print("🚀 正在進行預處理 (Tokenization)... 這只需要執行一次。")
    
    # 1. 載入原始資料集
    dataset = load_dataset("glue", "sst2", cache_dir=str(cfg.dataset_path))
    
    # 2. 載入 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/mobilebert-uncased")
    
    # 3. 定義 Tokenize 邏輯
    def tokenize_function(examples):
        return tokenizer(
            examples["sentence"], 
            truncation=True, 
            max_length=128
        )
    
    # 4. 執行並格式化
    tokenized_datasets = dataset.map(
        tokenize_function, 
        batched=True, 
        num_proc=os.cpu_count()  # 💡 這裡可以用上你所有的 CPU 核心來加速
    )
    
    # 移除不需要的欄位，保留 BERT 需要的格式
    tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format("torch")
    
    # 5. 儲存到硬碟
    tokenized_datasets.save_to_disk(str(tokenized_path))
    print(f"✨ 預處理完成！資料已儲存至：{tokenized_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.toml")
    args = parser.parse_args()

    print(f"Loading config from {args.config}...")
    cfg = LoRAConfig.from_toml(args.config)
    # ======== 【新增：鎖定絕對路徑】 ========
    cfg.log_path = Path(cfg.log_path).resolve()
    cfg.dataset_path = Path(cfg.dataset_path).resolve()
    # ========================================
    
    # 🚀 在啟動 Ray 之前執行
    prepare_data_on_head_node(cfg)

    # Load resources
    try:
        with open("./res.json", "r") as f: resource_alloc = json.load(f)
    except: 
        print("Warning: res_decpu.json not found, using empty allocation.")
        resource_alloc = {"CPU": {}, "GPU": {}}

    # Setup logging
    log_path = Path(cfg.log_path)
    log_path.mkdir(parents=True, exist_ok=True)
    result_output_path = log_path / "Running_Results.txt"
    
    with result_output_path.open("a+") as f:
        f.write(f"\n{'='*40}\nExperiment started at: {(datetime.now(UTC) + timedelta(hours=8)).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")
        f.write(f"Model: {cfg.model_type}, Hyper_num: {cfg.hyper_num}, Stop_Iterations: {cfg.stop_iterations}\n")
        f.write(f"Resource allocation: {json.dumps(resource_alloc)}\n{'='*40}\n")

    # Ray Init
    print(f"Connecting to Ray cluster at {cfg.head_node_ip}...")
    runtime_env = {
        "working_dir": ".",
        "excludes": [
            "data/", "my_model/", "ray_results/", "pytorch-cifar/", 
            "**/__pycache__/*", "**/.venv/*", "**/.git/*"
        ],
        # ⚠️ 新增這裡：強制讓所有 Ray Worker 進入 Hugging Face 離線模式
        "env_vars": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1"
        }
    }
    
    ray.init(
        address=f"ray://{cfg.head_node_ip}:10001",
        runtime_env=runtime_env
    )
    print("Ray initialized successfully.")

    print("Starting LoRATrialManager on head node...")
    # Pin Manager to Head Node for stability
    manager = LoRATrialManager.options(
        resources={f"node:{cfg.head_node_ip}": 0.01}
    ).remote(cfg, resource_alloc)
    
    # Wait for manager to be ready
    print("Waiting for manager status...")
    status_info = ray.get(manager.get_status.remote())
    resources = status_info[1]
    print(f"Manager ready. Found {len(resources)} resources.")
    
    # Start Workers
    print(f"Starting {len(resources)} Workers...")
    workers = []
    for res in resources:
        w = LoRAWorker.options(
            num_cpus=res["CPU"], 
            num_gpus=res["GPU"], 
            resources={res["node"]: 0.01}
        ).remote(
            res["id"], manager, cfg, res["CPU"], res["GPU"]
        )
        workers.append(w.run.remote())
    print("All Workers launched.")
    
    print("Starting Reporter...")
    reporter.options(
        resources={f"node:{cfg.head_node_ip}": 0.01}
    ).remote(manager, cfg.interval_report, cfg.log_path)
    
    print("Entering main loop. Waiting for trials to complete...")
    try:
        while not ray.get(manager.is_finish.remote()):
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Shutting down...")
    
    print("All trials completed.")
    
    states, _, perturbs, start_time, _ = ray.get(manager.get_status.remote())
    total_time = time.time() - start_time
    best_acc = max(s.accuracy for s in states)
    
    with result_output_path.open("a+") as f:
        f.write(f"Finished: Time={total_time:.2f}s, BestAcc={best_acc:.4f}, Perturbs={perturbs}\n")
    
    print(f"Best Accuracy: {best_acc:.4f}")
    ray.shutdown()
