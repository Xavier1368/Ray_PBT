import copy
from bisect import bisect_left
import math
import time
import csv
from datetime import UTC, datetime, timedelta
from typing import Any
from pathlib import Path

import numpy as np
import ray
import torch
from torch import optim



from .models import get_model
# 修改後
from .utils.config import TRIAL_COMPLETED, LoRAConfig
from .utils.dataclass import LoRAHyperparameters, Checkpoint, _move_to_cpu
from .utils.states import LoRATrialState

@ray.remote
class LoRATrialManager:
    def __init__(self, cfg: LoRAConfig, resource_allocation: dict):
        self.cfg = cfg
        self.start_time = time.time()
        self.states: list[LoRATrialState] = []
        self.resource: list[dict] = []
        self.resource_status: dict[str, set[int]] = {"running": set(), "idle": set()}
        self.cpu_speeds: dict[int, float] = {}
        self.max_iteration = 0
        self.max_acc = 0.0
        self.perturbs = 0
        self.finish_count = 0
        self.best_accuracy_so_far = 0.0
        self.rng = np.random.default_rng()

        # CSV Logging
        log_dir = Path(cfg.log_path)
        csv_folder = log_dir / f"Curves_CSV_Trial{cfg.hyper_num}_{cfg.model_type}"
        csv_folder.mkdir(parents=True, exist_ok=True)
        timestamp = (datetime.now(UTC) + timedelta(hours=8)).strftime('%Y-%m-%d_%H-%M-%S')
        self.csv_path = csv_folder / f"LoRAPBT_{cfg.model_type}_{timestamp}.csv"
        self.comm_csv_path = csv_folder / f"CommCosts_{cfg.model_type}_{timestamp}.csv"
        self.lora_train_time_csv_path = csv_folder / f"LoRATrainTime_{cfg.model_type}_{timestamp}.csv"
        
        with open(self.csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_time_s", "trial_id", "iteration", "trial_accuracy", "best_accuracy_so_far", "lora_rank"])

        with open(self.comm_csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_time_s", "trial_id", "worker_id", "wait_task_time", "download_weight_time", "upload_weight_time", "actual_train_time", "iterations_run"])

        with open(self.lora_train_time_csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_time_s", "trial_id", "iteration", "actual_train_time", "iterations_run", "lora_rank"])

        # Initialize trials
# Initialize trials
        model = get_model(cfg.model_type)
        
        # # ⚠️ 【關鍵修改】：把一開始用來佔位的 dummy_optimizer 也換成 AdamW！
        # dummy_optimizer = optim.AdamW(
        #     model.parameters(), 
        #     lr=1e-4, 
        #     betas=(0.9, 0.999) # 給個預設值，之後會被 PBT 的 hps.momentum 覆蓋
        # )

        # 【修改後】 - 嚴格過濾出 LoRA 需要訓練的參數
        lora_params = [p for p in model.parameters() if p.requires_grad]
        dummy_optimizer = optim.AdamW(
            lora_params, 
            lr=1e-4, 
            betas=(0.9, 0.999) 
        )

        for i in range(cfg.hyper_num):
            hps = LoRAHyperparameters(
                # AdamW 的學習率通常在 1e-5 到 5e-4 之間
                lr_full=self.rng.uniform(1e-5, 1e-4),
                lr_lora=self.rng.uniform(5e-5, 5e-4), # LoRA 通常需要稍大一點的 LR
                # momentum=self.rng.uniform(0.85, 0.99), # 映射到 AdamW 的 beta1，通常在 0.9 左右
                momentum=0.9,
                weight_decay=self.rng.uniform(1e-3, 1e-1), # AdamW 的 Weight Decay 通常較大
                batch_size=int(self.rng.choice(cfg.batch_size_options)),
                lora_r=int(cfg.lora_r),
                model_type=cfg.model_type
            )
            ckpt = Checkpoint(
                model_state_dict=_move_to_cpu(model.state_dict()), 
                optimizer_state_dict=_move_to_cpu(dummy_optimizer.state_dict()),
                lora_r=0,
                use_lora=False
            )
            # ======== 【修改：把實體存進 Ray 記憶體庫，只保留號碼牌】 ========
            ckpt_ref = ray.put(ckpt)
            self.states.append(LoRATrialState(id=i, hps=hps, checkpoint=ckpt_ref))
            # =============================================================
            # self.states.append(LoRATrialState(id=i, hps=hps, checkpoint=ckpt))

        # Initialize resources
        res_id_gen = 0
        for node in ray.nodes():
            addr = node["NodeManagerAddress"]
            cpu_alloc = resource_allocation.get("CPU", {}).get(addr, 0)
            gpu_alloc = resource_allocation.get("GPU", {}).get(addr, 0)
            
            node_cpus = node["Resources"].get("CPU", 0)
            if addr == cfg.head_node_ip: node_cpus -= 1
            
            # Handle GPUs
            node_gpus = node["Resources"].get("GPU", 0)
            while gpu_alloc > 0 and node_gpus > 0:
                gpus_to_use = min(1, node_gpus) # ver6 logic seems to assign 1 GPU per actor if available
                self.resource.append({"id": res_id_gen, "CPU": 0, "GPU": gpus_to_use, "node": f"node:{addr}", "speed": 0.0, "used": 0.0})
                self.resource_status["idle"].add(res_id_gen)
                res_id_gen += 1
                gpu_alloc -= gpus_to_use
                node_gpus -= gpus_to_use
            
            # Handle CPUs
            while cpu_alloc > 0 and node_cpus > 0:
                cpus = min(cpu_alloc, node_cpus)
                self.resource.append({"id": res_id_gen, "CPU": cpus, "GPU": 0, "node": f"node:{addr}", "speed": 0.0, "used": 0.0})
                self.resource_status["idle"].add(res_id_gen)
                self.cpu_speeds[res_id_gen] = float('inf')
                res_id_gen += 1
                node_cpus -= cpus
        
        self.total_gpu_nodes = sum(1 for r in self.resource if r["GPU"] > 0)

    def _pick_lora_rank_for_worker(self, worker_id: int) -> int:
        ranks = sorted({int(r) for r in self.cfg.lora_r_options if int(r) > 0})
        if not ranks:
            return int(self.cfg.lora_r)

        worker_speed = self.resource[worker_id]["speed"]
        valid_speeds = sorted(
            {r["speed"] for r in self.resource if r["speed"] > 0}
        )

        if worker_speed <= 0 or not valid_speeds:
            return ranks[len(ranks) // 2]

        if len(valid_speeds) == 1:
            return ranks[len(ranks) // 2]

        # speed 越小代表越強；越強的節點配越大的 rank
        pos = bisect_left(valid_speeds, worker_speed)
        strength = 1.0 if len(valid_speeds) == 1 else 1.0 - (pos / (len(valid_speeds) - 1))
        idx = int(round(strength * (len(ranks) - 1)))
        return ranks[max(0, min(len(ranks) - 1, idx))]

    def get_next_trial(self, worker_id: int) -> list[tuple[int, LoRATrialState, int]] | None:
        if worker_id >= len(self.resource): return None
        res_info = self.resource[worker_id]
        is_gpu = res_info["GPU"] > 0

        # ======== 【修正重點 1：將 opts 提前定義】 ========
        opts = self.cfg.batch_size_options 
        max_iter_current = max(s.iteration for s in self.states) if self.states else 0
        # ===============================================

        is_late_stage = (
            # (self.finish_count / self.cfg.hyper_num) > self.cfg.late_stage_threshold or
            (max_iter_current / self.cfg.stop_iterations) >=  self.cfg.late_stage_threshold # 0.9 
        )
        if is_late_stage and not is_gpu:
            return None
        
        remaining_unfinished_trials = self.cfg.hyper_num - self.finish_count
        is_sprint_mode = remaining_unfinished_trials <= self.total_gpu_nodes

        # 基本資格審查
        eligible_trials = []
        for state in self.states:
            if state.iteration >= self.cfg.stop_iterations or state.accuracy >= self.cfg.stop_acc: continue
            if state.resource_id != -1: continue 
            if not is_gpu and state.last_worker_id == worker_id and state.consecutive_runs >= self.cfg.consecutive_run_limit:
                continue
            eligible_trials.append(state)

        if not eligible_trials: return None

        # max_iter_current = max(s.iteration for s in self.states) if self.states else 0
        valid_accs = [s.accuracy for s in self.states if s.accuracy > 0]
        min_acc = min(valid_accs) if valid_accs else 0.0

        # ======== 【秩權重感知調度 (Rank-Aware Scheduling)】 ========
        if is_gpu:
            # 1. 取得目前所有 GPU 的速度並排序 (speed 越小代表越快)
            gpu_speeds_list = sorted([r["speed"] for r in self.resource if r["GPU"] > 0 and r["speed"] > 0])
            my_speed = res_info["speed"]
            
            # 2. 決定自己的強度百分比 (0=最快, 1=最慢)
            if not gpu_speeds_list or my_speed == 0:
                my_perf_rank = 0.5 # 沒數據時假設中等
            else:
                # 找到自己在速度列表中的位置
                pos = 0
                for s in gpu_speeds_list:
                    if my_speed <= s: break
                    pos += 1
                my_perf_rank = pos / len(gpu_speeds_list)

            # 3. 排序候選 Trial (Iteration 越小越落後)
            eligible_trials.sort(key=lambda s: s.iteration)
            
            # 4. 挑選「落後候選池」 (例如前 30% 最落後的 Trial，確保整體進度，不產生 Stragglers)
            pool_size = max(1, math.ceil(len(eligible_trials) * 0.3))
            lagging_pool = eligible_trials[:pool_size]
            
            # 5. 從池子中根據「節點強度」挑選「對應 Rank」的任務
            # 強節點 (my_perf_rank 接近 0) -> 挑選 Rank 較大的 (e.g. 32)
            # 弱節點 (my_perf_rank 接近 1) -> 挑選 Rank 較小的 (e.g. 4)
            # 先將池子內的 Trial 依照 Rank 從大到小排序
            lagging_pool.sort(key=lambda s: s.hps.lora_r, reverse=True)
            
            # 根據自己的強度百分比映射到池子中的索引
            target_idx = int(my_perf_rank * (len(lagging_pool) - 1))
            selected_states = [lagging_pool[target_idx]]
            
        else:
            # CPU 邏輯不變
            chunk_size = 1
            node_speed = res_info["speed"]
            valid_cpu_speeds = [s for s in self.cpu_speeds.values() if s < float('inf')]
            # opts = self.cfg.batch_size_options
            
            if not valid_cpu_speeds or node_speed == 0: 
                allowed_max_batch = opts[len(opts)//2]
            else:
                fastest, slowest = min(valid_cpu_speeds), max(valid_cpu_speeds)
                perf = 1.0 if fastest == slowest else (slowest - node_speed) / (slowest - fastest)
                allowed_max_batch = opts[0] + (opts[-1] - opts[0]) * perf
                
            allowed_max_batch = min(opts[len(opts)//2], allowed_max_batch)
            cpu_eligible = [
                s for s in eligible_trials 
                if s.hps.batch_size <= allowed_max_batch and (max_iter_current - s.iteration) <= 3
            ]
            
            if cpu_eligible:
                cpu_eligible.sort(key=lambda s: (s.hps.batch_size, -s.iteration))
                selected_states = cpu_eligible[:chunk_size]
            else:
                return None 
        # =========================================================

        assigned_rank = self._pick_lora_rank_for_worker(worker_id)

        # ======== 【後續動態 Iteration 計算邏輯保持不變】 ========
        results = []
        for s in selected_states:
            s.hps.lora_r = assigned_rank
            is_weak_gpu = False
            interval_duration = self.cfg.interval_check
            if is_gpu:
                lead_ratio = s.accuracy / (min_acc + 1e-6)
                accelerate_threshold = getattr(self.cfg, "accelerate_threshold", 0.85)
                
                # 1. 取得目前所有 GPU 的有效速度資料 (排除 speed 為 0 的新節點)
                gpu_speeds = [r["speed"] for r in self.resource if r["GPU"] > 0 and r["speed"] > 0]
                
                # 2. 定義「弱 GPU」：如果該節點速度比平均值慢 20%，或是屬於速度最慢的後 50%
                
                if gpu_speeds and res_info["speed"] > 0:
                    avg_speed = sum(gpu_speeds) / len(gpu_speeds)
                    # 如果這張卡跑一個 iteration 的時間比平均值長 (即比較慢)，判定為弱
                    if res_info["speed"] > avg_speed * 1.2:
                        is_weak_gpu = True
                        
                remaining_iterations = self.cfg.stop_iterations - s.iteration
                if is_sprint_mode:
                    s.hps.batch_size = opts[-1] # 此處現在可以正常抓到 opts
                    interval_duration = remaining_iterations # 衝刺到底
                # # ======== 【修改後的判斷式】 ========
                # # 如果是較弱的 GPU，則減少它的 interval_duration，避免它一次卡住任務太久
                elif is_weak_gpu and s.hps.batch_size < opts[len(opts)//2] and not is_late_stage:
                    interval_duration = max(1, math.ceil(self.cfg.interval_check / 2))
                elif (s.accuracy >= accelerate_threshold and lead_ratio >= 1.2) and s.hps.batch_size > opts[len(opts)//2]:
                    interval_duration *= 3
                elif (s.accuracy >= accelerate_threshold or lead_ratio >= 1.2) and s.hps.batch_size >= opts[len(opts)//2]:
                    interval_duration *= 2
                elif is_late_stage and s.hps.batch_size >= opts[len(opts)//2]:
                    interval_duration = max(interval_duration, math.ceil(self.cfg.interval_check * 1.5))
                # 2. 【碎步吸收機制】：
                # 如果照目前的 interval_duration 跑完，距離終點只剩下 1~2 圈 (碎步)
                # 為了避免下一次浪費極大的通訊開銷來跑這 1~2 圈，直接強迫它一次跑到終點！
                if 0 < (remaining_iterations - interval_duration) < self.cfg.interval_check:
                    interval_duration = remaining_iterations
                iterations_to_run = max(1, min(remaining_iterations, interval_duration))
            else:
                interval_duration = max(1, self.cfg.interval_check // 2)
                iterations_to_run = max(1, min(self.cfg.stop_iterations - s.iteration, interval_duration))

            if not self.cfg.lora_switch:
                s.use_lora = True
                s.resource_id = worker_id
            else:
                # LoRA 判斷
                s.use_lora = (s.iteration >= 100)

                # 依據你的策略，這裡可以寫 False (不給弱卡跑) 或 True (強迫弱卡跑省力模式)
                # if is_weak_gpu:
                #     s.use_lora = True

                s.resource_id = worker_id
                if s.last_worker_id == worker_id: s.consecutive_runs += 1
                else: s.consecutive_runs = 1
            
            results.append((s.id, copy.deepcopy(s), iterations_to_run))
        
        self.resource_status["idle"].discard(worker_id)
        self.resource_status["running"].add(worker_id)
        res_info["used"] += 1
        return results

    # def get_next_trial(self, worker_id: int) -> list[tuple[int, LoRATrialState, int]] | None:
    #     if worker_id >= len(self.resource): return None
    #     res_info = self.resource[worker_id]
    #     is_gpu = res_info["GPU"] > 0

    #     # 晚期淘汰：訓練尾聲拒絕 CPU 參與，讓 GPU 專心衝刺
    #     is_late_stage = (self.finish_count / self.cfg.hyper_num) > self.cfg.late_stage_threshold
    #     if is_late_stage and not is_gpu:
    #         return None
        
    #     # 1. 計算還有多少個 Trial 還沒跑完
    #     remaining_unfinished_trials = self.cfg.hyper_num - self.finish_count
    
    #     # 2. 判斷是否進入「收尾衝刺」：剩下的 Trial 數量比 GPU 數量還少
    #     is_sprint_mode = remaining_unfinished_trials <= self.total_gpu_nodes

    #     # 基本資格審查
    #     eligible_trials = []
    #     for state in self.states:
    #         if state.iteration >= self.cfg.stop_iterations or state.accuracy >= self.cfg.stop_acc: continue
    #         if state.resource_id != -1: continue 
    #         if not is_gpu and state.last_worker_id == worker_id and state.consecutive_runs >= self.cfg.consecutive_run_limit:
    #             continue
    #         eligible_trials.append(state)

    #     if not eligible_trials: return None

    #     max_ep_current = max(s.iteration for s in self.states) if self.states else 0
        
    #     # 獲取當前族群最低 Acc (排除剛開始還沒分數的)
    #     valid_accs = [s.accuracy for s in self.states if s.accuracy > 0]
    #     min_acc = min(valid_accs) if valid_accs else 0.0

    #     # ======== 【非同步排程邏輯 (Asynchronous Scheduling)】 ========
    #     if is_gpu:
    #         # GPU 優先法則
    #         # ======== 【修改這裡：取消分塊，強制一卡一任務】 ========
    #         chunk_size = 1 
    #         # ====================================================
    #         eligible_trials.sort(key=lambda s: (self.max_iteration - s.iteration), reverse=True)
            
    #         # # --- 動態分塊 (Dynamic Chunking) ---
    #         # total_cpu_nodes = len(self.resource) - self.total_gpu_nodes
    #         # remaining_trials = self.cfg.hyper_num - self.finish_count
    #         # safe_numerator = max(0, remaining_trials - total_cpu_nodes)
    #         # base_chunk = max(1, math.floor(safe_numerator / max(1, self.total_gpu_nodes)))
            
    #         # valid_gpu_speeds = [r["speed"] for r in self.resource if r["GPU"] > 0 and r["speed"] > 0]
    #         # node_speed = res_info["speed"]

    #         # if not valid_gpu_speeds or node_speed == 0 or is_late_stage:
    #         #     chunk_size = base_chunk
    #         # else:
    #         #     avg_gpu_speed = sum(valid_gpu_speeds) / len(valid_gpu_speeds)
    #         #     perf_ratio = avg_gpu_speed / node_speed
    #         #     clamped_ratio = max(0.75, min(1.25, perf_ratio))
    #         #     chunk_size = math.ceil(base_chunk * clamped_ratio)
    #         # chunk_size = max(1, min(len(eligible_trials), chunk_size))
            
    #     else:
    #         # --- CPU 專屬防呆 ---
    #         node_speed = res_info["speed"]
    #         valid_cpu_speeds = [s for s in self.cpu_speeds.values() if s < float('inf')]
    #         opts = self.cfg.batch_size_options
            
    #         if not valid_cpu_speeds or node_speed == 0: 
    #             allowed_max_batch = opts[len(opts)//2]
    #         else:
    #             fastest, slowest = min(valid_cpu_speeds), max(valid_cpu_speeds)
    #             perf = 1.0 if fastest == slowest else (slowest - node_speed) / (slowest - fastest)
    #             allowed_max_batch = opts[0] + (opts[-1] - opts[0]) * perf
                
    #         allowed_max_batch = min(opts[len(opts)//2], allowed_max_batch)
    #         cpu_eligible = [
    #             s for s in eligible_trials 
    #             if s.hps.batch_size <= allowed_max_batch and (max_ep_current - s.iteration) <= 3
    #         ]
            
    #         if cpu_eligible:
    #             cpu_eligible.sort(key=lambda s: (s.hps.batch_size, -s.iteration))
    #             eligible_trials = cpu_eligible
    #         else:
    #             return None 
    #         chunk_size = 1
    #     # =========================================================

    #     # ======== 【動態 Iteration 倍率計算】 ========
    #     results = []
    #     selected_states = eligible_trials[:chunk_size]
        
    #     for s in selected_states:
    #         # 1. 決定基礎 Interval
    #         interval_duration = self.cfg.interval_check
            
    #         if is_gpu:
    #             # 策略 A：相對領先倍率 (贏過最差者 1.25 倍)
    #             lead_ratio = s.accuracy / (min_acc + 1e-6)
                
    #             # 策略 B：絕對門檻 (達到 lora_disable_threshold)
    #             abs_threshold = getattr(self.cfg, "lora_disable_threshold", 0.8)
                
    #             if is_sprint_mode:
    #                 # 衝刺模式：別再管 interval_check 了，直接計算到終點還剩多少 Iteration
    #                 iterations_to_run = self.cfg.stop_iterations - s.iteration
    #             elif s.accuracy >= abs_threshold and lead_ratio >= 1.25:
    #                 # 雙重標竿達成：最強衝刺模式
    #                 interval_duration *= 3
    #             elif s.accuracy >= abs_threshold or lead_ratio >= 1.2:
    #                 # 單一標竿達成：加速模式
    #                 interval_duration *= 2
    #             elif is_late_stage:
    #                 # 訓練尾聲：GPU 普遍加速
    #                 interval_duration = max(interval_duration, math.ceil(self.cfg.interval_check * 1.5))

    #         # 如果是 CPU，強制縮短間隔 (避免卡住任務太久)
    #         else:
    #             interval_duration = max(1, self.cfg.interval_check // 2)

    #         # 2. 決定是否使用 LoRA
    #         s.use_lora = self._should_use_lora(s)
    #         if s.lora_consecutive_count >= 2: s.use_lora = False
            
    #         if s.use_lora: s.lora_consecutive_count += 1
    #         else: s.lora_consecutive_count = 0
            
    #         s.resource_id = worker_id
    #         if s.last_worker_id == worker_id: s.consecutive_runs += 1
    #         else: s.consecutive_runs = 1
            
    #         # 3. 限制不超過總 Iteration
    #         iterations_to_run = max(1, min(self.cfg.stop_iterations - s.iteration, interval_duration))
    #         results.append((s.id, copy.deepcopy(s), iterations_to_run))
        
    #     self.resource_status["idle"].discard(worker_id)
    #     self.resource_status["running"].add(worker_id)
    #     res_info["used"] += 1
    #     return results

    def _should_use_lora(self, state: LoRATrialState) -> bool:
        
        # 1. 最基礎防呆 (起步階段絕對不用 LoRA，建立良好全參數底子)
        if self.max_iteration == 0 or state.iteration == 0 :
            return False
        
        # ======== [ 優先級最高：高分畢業門檻 (Capacity Unlocking) ] ========
        # 只要達到精細雕琢期，絕對不開 LoRA (即使它 Epoch 嚴重落後也不開！)
        if state.accuracy >= getattr(self.cfg, "lora_disable_threshold", 0.8):
            return False
        # =========================================================

        # 2. 絕對救援機制 (既然你分數沒到 0.8，但 Epoch 落後太多，就開 LoRA 趕火車)
        lag_ratio = (self.max_iteration - state.iteration) / self.max_iteration
        if lag_ratio >= getattr(self.cfg, "lag_ratio_threshold", 0.3):
            return True

        # 3. 爛蘋果防呆 (針對 SST-2 二元分類，瞎猜是 0.5)
        # 如果連 0.55 都不到，代表模型根本沒學到東西，用全參數打底比較穩
        if state.accuracy <= 0.55:
            return False
        
                # 4. 常規相對邏輯 (既然你介於 55% ~ 80% 之間，我們看相對差距)
        # 如果全班最高分也才 60% 出頭，大家都在撞牆期，改用 Epoch 落後來判定
        if self.max_acc < 0.6: 
            return (self.max_iteration - state.iteration) > getattr(self.cfg, "lora_iteration_lag", 100)

        # 3. 常規相對邏輯 (Accuracy-based)
        return state.accuracy < (self.max_acc * getattr(self.cfg, "lora_acc_threshold_ratio", 0.85))

    def report_results(self, worker_id: int, results: list[dict], release_worker: bool = True):
        res_info = self.resource[worker_id]
        current_elapsed_time = time.time() - self.start_time
        
        for r in results:
            tid = r["id"]
            s = self.states[tid]
            s.accuracy = r["accuracy"]
            s.iteration += r["iterations_run"]
            s.run_time += r["run_time"]
            s.checkpoint = r["checkpoint"]
            s.was_lora_last_time = r["use_lora"]
            s.resource_id = -1
            s.last_worker_id = worker_id
            
            if s.accuracy > self.best_accuracy_so_far: self.best_accuracy_so_far = s.accuracy
            self.max_acc = max(self.max_acc, s.accuracy)
            self.max_iteration = max(self.max_iteration, s.iteration)
            
            # CSV Log
            with open(self.csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([current_elapsed_time, tid, s.iteration, s.accuracy, self.best_accuracy_so_far, s.hps.lora_r])
            
            # New Communication Cost Log
            with open(self.comm_csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    current_elapsed_time,
                    tid,
                    worker_id,
                    r.get("wait_task_time", 0.0),
                    r.get("download_weight_time", 0.0),
                    r.get("upload_weight_time", 0.0),
                    r.get("actual_train_time", 0.0),
                    r.get("iterations_run", 0)
                ])
            
            # Log LoRA training time if LoRA was used
            if r.get("use_lora", False):
                with open(self.lora_train_time_csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        current_elapsed_time,
                        tid,
                        s.iteration,
                        r.get("actual_train_time", 0.0),
                        r.get("iterations_run", 0),
                        s.hps.lora_r
                    ])
            
            if s.iteration >= self.cfg.stop_iterations or s.accuracy >= self.cfg.stop_acc:
                self.finish_count += 1
                s.resource_id = TRIAL_COMPLETED
            
            # Speed update
            # ======== 【修改：Speed 速度正規化 (Normalized Speed)】 ========
            # 因為 PBT 會動態改變 Batch Size，單純用 Iteration 算時間不公平。
            # 改為計算「處理每 1000 筆樣本的時間」，這樣算力強的硬體即使扛大 Batch Size，速度指標依然會是最快的。
            batch_size = s.hps.batch_size
            iterations_run = r["iterations_run"]
            
            if batch_size * iterations_run > 0:
                # 速度定義 = (執行時間 / 處理的總 Batch 數量) * 1000
                normalized_speed = (r["run_time"] / (batch_size * iterations_run)) * 1000
                res_info["speed"] = normalized_speed
                
                # 分別紀錄 CPU 的速度，以利後續 Straggler Isolation
                if res_info["GPU"] == 0: 
                    self.cpu_speeds[worker_id] = normalized_speed
            # ==========================================================
            
            # PBT Mutation
            self._maybe_mutate(tid)

        # ======== 【新增：判斷是否為 Chunk 的最後一筆】 ========
        if release_worker:
            self.resource_status["running"].discard(worker_id)
            self.resource_status["idle"].add(worker_id)
        # =======================================================

    def _maybe_mutate(self, tid: int):
        accs = [s.accuracy for s in self.states if s.accuracy > 0]
        if len(accs) < 4: return
        
        q = sorted(accs)
        num = math.ceil(len(q) * self.cfg.quantile_fraction)
        lower_bound = q[num-1]
        
        s = self.states[tid]
        if s.accuracy <= lower_bound:
            # ================= [ 第一件事：擴大基因庫 (前 75%) ] =================
            upper_bound_val_75 = np.percentile(accs, 25) 
            eligible_best = [st for st in self.states if st.accuracy >= upper_bound_val_75]
            
            if not eligible_best: return
            best = self.rng.choice(eligible_best)

            # ================= [ 第二件事：傳遞舊大腦與進度同步 ] =================
            # # 1. 繼承大腦 (O(1) 速度)
            # s.checkpoint = best.checkpoint
            
            # # 2. 繼承年齡、成績與狀態 (極度重要！否則 Iteration 排序與排程會亂掉)
            # s.iteration = best.iteration
            # s.accuracy = best.accuracy
            # s.was_lora_last_time = best.was_lora_last_time

            # 1. 領出好學生的大腦
            actual_ckpt = ray.get(best.checkpoint)
            
            # 2. 複製一份一模一樣的 (包含權重 + 滿滿的 Optimizer 歷史動量！)
            new_ckpt = copy.deepcopy(actual_ckpt)
            
            # 3. 存進 Ray，把全新的專屬號碼牌交給落後者
            s.checkpoint = ray.put(new_ckpt)

            # ================= [ 第三件事：不過度突變 (50% 穩定機率) ] =================
            opts = self.cfg.batch_size_options
                
            if self.rng.random() < 0.25:
                # 25% 機率：大洗牌 (Resample) - 【移除 momentum 抽樣】
                s.hps.lr_full = float(10 ** self.rng.uniform(-5, -3.5))    
                s.hps.lr_lora = float(10 ** self.rng.uniform(-4.5, -3))    
                s.hps.weight_decay = float(10 ** self.rng.uniform(-4, -1)) 
                s.hps.batch_size = int(self.rng.choice(opts))
            else:
                # 75% 機率：繼承好學生的基因，並進行微調 (Perturb)
                s.hps = copy.deepcopy(best.hps)
                
                # 💡 【修改】：從微調清單中徹底刪除 "momentum"
                for attr in ["lr_full", "lr_lora", "weight_decay"]:
                    mul = self.rng.choice([0.8, 1.2, 1.0, 1.0])
                    new_val = getattr(s.hps, attr) * mul
                    
                    # 針對不同參數加上安全邊界 (Clipping)
                    if attr == "weight_decay":
                        new_val = max(1e-8, min(0.5, new_val))
                    elif attr in ["lr_full", "lr_lora"]:
                        new_val = max(1e-6, min(2e-3, new_val))
                    elif attr == "batch_size":
                        new_val = int(new_val)
                        new_val = max(opts[0], min(opts[-1], new_val))
                        
                    setattr(s.hps, attr, new_val)
                
                # Batch Size 50% 機率平移一格
                if self.rng.choice([True, False]): 
                    try:
                        curr_idx = opts.index(s.hps.batch_size)
                    except ValueError:
                        curr_idx = len(opts) // 2
                    
                    shift = int(self.rng.choice([-1, 1, 1, 1])) 
                    new_idx = max(0, min(len(opts) - 1, curr_idx + shift))
                    s.hps.batch_size = opts[new_idx]
                
            # ================= [ 善後工作 ] =================
            s.consecutive_runs = 0
            s.lora_consecutive_count = 0
            self.perturbs += 1

    def is_finish(self): return self.finish_count >= self.cfg.hyper_num
    def get_status(self): return self.states, self.resource, self.perturbs, self.start_time, self.finish_count
