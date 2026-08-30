import argparse
import json
import time
import ray
from pathlib import Path
from datetime import UTC, datetime, timedelta

from src.utils.config import LoRAConfig
from src.trial_manager import LoRATrialManager
from src.worker import LoRAWorker
from src.reporter import reporter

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
    
    # Load resources
    try:
        with open("./res.json", "r") as f: resource_alloc = json.load(f)
    except: 
        print("Warning: res.json not found, using empty allocation.")
        resource_alloc = {"CPU": {}, "GPU": {}}

    # Setup logging
    log_path = Path(cfg.log_path)
    log_path.mkdir(parents=True, exist_ok=True)
    result_output_path = log_path / "Running_Results.txt"
    
    with result_output_path.open("a+") as f:
        f.write(f"\n{'='*40}\nExperiment started at: {(datetime.now(UTC) + timedelta(hours=8)).strftime('%Y-%m-%d %H:%M:%S UTC')}\n")
        f.write(f"Model: {cfg.model_type}, Hyper_num: {cfg.hyper_num}, Stop_Epochs: {cfg.stop_epochs}\n")
        f.write(f"Resource allocation: {json.dumps(resource_alloc)}\n{'='*40}\n")

    # Ray Init
    print(f"Connecting to Ray cluster at {cfg.head_node_ip}...")
    runtime_env = {
        "working_dir": ".",
        "excludes": [
            "data/", "my_model/", "ray_results/", "pytorch-cifar/",
            "**/__pycache__/*", "**/.venv/*", "**/.git/*"
        ]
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
