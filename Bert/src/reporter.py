import time
import ray
from ray.actor import ActorHandle
from pathlib import Path
from .utils.config import TRIAL_COMPLETED

@ray.remote
def reporter(manager: ActorHandle, freq: int, log_dir: Path):
    # 設定輸出的 TXT 檔案路徑
    # watch -t -n 1 cat Live_Dashboard.txt
    status_file = log_dir / "Live_Dashboard.txt"
    while True:
        states, resources, perturbs, start_time, finish_count = ray.get(manager.get_status.remote())
        elapsed = time.time() - start_time
        m, s = divmod(elapsed, 60); h, m = divmod(m, 60)
        
        # 用一個 List 來收集所有要輸出的文字
        lines = []

        print("\n" * 2 + "="*30 + " Resource Status " + "="*30)
        lines.append("\n" * 2 + "="*30 + " Resource Status " + "="*30)
        for res in resources:
            rid, cpus, gpus, node = res["id"], res["CPU"], res["GPU"], res["node"]
            ip = node.split(":")[-1]
            print(f"| ID:{rid:>3d} | IP:{ip:<15} | CPU:{cpus:>4.1f} | GPU:{gpus:>4.1f} | Speed:{res['speed']:6.3f}s/iter | Used:{res['used']:<4.1f} |")
            lines.append(f"| ID:{rid:>3d} | IP:{ip:<15} | CPU:{cpus:>4.1f} | GPU:{gpus:>4.1f} | Speed:{res['speed']:6.3f}s/iter | Used:{res['used']:<4.1f} |")
        print(f"\nTime: {int(h):02d}:{int(m):02d}:{int(s):02d} | Perturbs: {perturbs} | Finished: {finish_count}/{len(states)}")
        lines.append(f"\nTime: {int(h):02d}:{int(m):02d}:{int(s):02d} | Perturbs: {perturbs} | Finished: {finish_count}/{len(states)}")
        
        header = "| ID   | Status   |  CPU/GPU  |        IP        | Iter  | Accuracy | LR         | Momentum | WD       | Batch | LoRA | Time (s) |"
        border = "+" + "-" * (len(header) - 2) + "+"
        
        print(border)
        print(header)
        print(border)
        
        lines.append(border)
        lines.append(header)
        lines.append(border)

        for s in states:
            status = "PENDING"
            res_ip = ""
            res_alloc = " 0.0/0.0 "
            
            if s.resource_id >= 0:
                try:
                    res_info = resources[s.resource_id]
                    status = "RUNNING"
                    res_ip = res_info["node"].split(":")[-1]
                    res_alloc = f"{res_info['CPU']:>4.1f}/{res_info['GPU']:<4.1f}"
                except IndexError:
                    status = "ERROR"
            elif s.resource_id == TRIAL_COMPLETED:
                status = "FINISH "

            lr = s.hps.get_current_lr(s.use_lora)
            print(f"| {s.id:04d} | {status:^8} | {res_alloc} | {res_ip:<16} | {s.iteration:>5} | {s.accuracy:.6f} | {lr:.8f} | {s.hps.momentum:.6f} | {s.hps.weight_decay:.2e} | {s.hps.batch_size:>5} | {'Y' if s.use_lora else 'N':^4} | {s.run_time:>8.1f} |")
            lines.append(f"| {s.id:04d} | {status:^8} | {res_alloc} | {res_ip:<16} | {s.iteration:>5} | {s.accuracy:.6f} | {lr:.8f} | {s.hps.momentum:.6f} | {s.hps.weight_decay:.2e} | {s.hps.batch_size:>5} | {'Y' if s.use_lora else 'N':^4} | {s.run_time:>8.1f} |")
        print(border)
        lines.append(border)
        
        # 將 List 結合成單一字串
        output_str = "\n".join(lines)
        
        # (選擇性) 依然保留印在終端機的功能
        print("\n" * 2 + output_str)
        
        # 覆寫模式 ("w") 寫入 TXT 檔
        with open(status_file, "w") as f:
            f.write(output_str + "\n")

        if finish_count >= len(states): break
        time.sleep(freq)
