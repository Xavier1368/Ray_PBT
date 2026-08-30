import copy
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
        self.max_epoch = 0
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
        
        with open(self.csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_time_s", "trial_id", "epoch", "trial_accuracy", "best_accuracy_so_far"])

        with open(self.comm_csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_time_s", "trial_id", "worker_id", "wait_task_time", "download_weight_time", "upload_weight_time", "actual_train_time", "epochs_run"])

        # Initialize trials
        model = get_model(cfg.model_type)
        dummy_optimizer = optim.SGD(model.parameters(), lr=0.1)
        for i in range(cfg.hyper_num):
            hps = LoRAHyperparameters(
                lr_full=self.rng.uniform(1e-4, 1e-1),
                lr_lora=self.rng.uniform(1e-4, 2e-1),
                momentum=self.rng.uniform(1e-4, 1.0),
                weight_decay=self.rng.uniform(1e-7, 1e-6),
                # ======== 【修改：改成隨機抽取】 ========
                # 注意：包一層 int() 是為了避免 numpy.int64 型別在 Ray 傳輸時可能產生的報錯
                batch_size=int(self.rng.choice(cfg.batch_size_options)), 
                # ========================================
                model_type=cfg.model_type
            )
            ckpt = Checkpoint(model_state_dict=_move_to_cpu(model.state_dict()), 
                             optimizer_state_dict=_move_to_cpu(dummy_optimizer.state_dict()))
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

    # def get_next_trial(self, worker_id: int) -> list[tuple[int, LoRATrialState, int]] | None:
    #     if worker_id >= len(self.resource): return None
    #     res_info = self.resource[worker_id]
    #     is_gpu = res_info["GPU"] > 0

    #     # 晚期淘汰：訓練尾聲拒絕 CPU 參與，讓 GPU 專心衝刺
    #     is_late_stage = (self.finish_count / self.cfg.hyper_num) > self.cfg.late_stage_threshold
    #     if is_late_stage and not is_gpu:
    #         return None

    #     # 基本資格審查
    #     eligible_trials = []
    #     for state in self.states:
    #         if state.epoch >= self.cfg.stop_epochs or state.accuracy >= self.cfg.stop_acc: continue
    #         if state.resource_id != -1: continue # 確保目前沒人在跑
    #         # 反親和性：避免 CPU 陷入特定任務的惡性循環
    #         if not is_gpu and state.last_worker_id == worker_id and state.consecutive_runs >= self.cfg.consecutive_run_limit:
    #             continue
    #         eligible_trials.append(state)

    #     if not eligible_trials: return None

    #     max_ep_current = max(s.epoch for s in self.states) if self.states else 0

    #     # ======== 【非同步排程邏輯 (Asynchronous Scheduling)】 ========
    #     node_speed = res_info["speed"]
    #     is_fast_gpu = False
        
    #     if is_gpu:
    #         # 取得所有已經有測速紀錄的 GPU 速度 (花費時間)
    #         valid_gpu_speeds = [r["speed"] for r in self.resource if r["GPU"] > 0 and r["speed"] > 0]
            
    #         if not valid_gpu_speeds or node_speed == 0:
    #             # 剛開局大家都還沒資料，預設先給過 (反正 epoch=0 會強制被擋下來只跑 1 epoch)
    #             is_fast_gpu = True 
    #         else:
    #             avg_gpu_speed = sum(valid_gpu_speeds) / len(valid_gpu_speeds)
    #             # 速度紀錄的是「時間」，時間越短越快。
    #             # 只要這張卡的花費時間 <= 平均時間的 1.15 倍 (容忍一點波動)，就認定是「快卡」
    #             is_fast_gpu = node_speed <= (avg_gpu_speed * 1.15)

    #         # GPU 優先法則：永遠先挑選「最落後」與「Batch 最大」的硬骨頭！
    #         eligible_trials.sort(key=lambda s: (self.max_epoch - s.epoch, s.hps.batch_size), reverse=True)
            
    #         # 強制關閉 Chunking，讓 GPU 每次只處理 1 個 Trial
    #         chunk_size = 1
            
    #     else:
    #         # --- CPU 專屬防呆機制 ---
    #         node_speed = res_info["speed"]
    #         valid_cpu_speeds = [s for s in self.cpu_speeds.values() if s < float('inf')]
    #         opts = self.cfg.batch_size_options
            
    #         if not valid_cpu_speeds or node_speed == 0: 
    #             allowed_max_batch = opts[len(opts)//2]
    #         else:
    #             fastest, slowest = min(valid_cpu_speeds), max(valid_cpu_speeds)
    #             perf = 1.0 if fastest == slowest else (slowest - node_speed) / (slowest - fastest)
    #             allowed_max_batch = opts[0] + (opts[-1] - opts[0]) * perf
                
    #         # 1. 強制鎖死 CPU Batch Size 最高 64
    #         allowed_max_batch = min(opts[len(opts)//2], allowed_max_batch)

    #         # 2. 隔離落後者 (Straggler Isolation)
    #         # 雖然沒有路障了，但依然絕對禁止 CPU 去接「嚴重落後」的任務！
    #         # 如果 CPU 接了落後任務，會導致 GPU 想救也救不了。
    #         cpu_eligible = [
    #             s for s in eligible_trials 
    #             if s.hps.batch_size <= allowed_max_batch and (max_ep_current - s.epoch) <= 3
    #         ]
            
    #         if cpu_eligible:
    #             # CPU 專挑 Batch Size 小、且跑在最前面的領先群 (這樣就算 CPU 慢，也不會卡住底層的落後者)
    #             cpu_eligible.sort(key=lambda s: (s.hps.batch_size, -s.epoch))
    #             eligible_trials = cpu_eligible
    #         else:
    #             return None # 寧可待機，也不去雷隊友
                
    #         chunk_size = 1
    #     # =========================================================

    #     # ======== 【打包派發與狀態更新】 ========
    #     selected_states = eligible_trials[:chunk_size]
    #     results = []
    #     for s in selected_states:
    #         s.use_lora = self._should_use_lora(s)
    #         if s.lora_consecutive_count >= 2: s.use_lora = False
            
    #         if s.use_lora: s.lora_consecutive_count += 1
    #         else: s.lora_consecutive_count = 0
            
    #         s.resource_id = worker_id
    #         if s.last_worker_id == worker_id: s.consecutive_runs += 1
    #         else: s.consecutive_runs = 1
            
    #         # 🔴 動態 Interval 決定邏輯 (加入慢卡防禦機制)
    #         if s.epoch == 0:
    #             # 情境 A：剛起步 (epoch=0)，一律只跑 1 個 epoch 來產生精準測速資料
    #             dynamic_interval = 1
    #         elif is_gpu and is_fast_gpu and (self.max_epoch - s.epoch) >= 1:
    #             # 情境 B：必須是「快卡 (如 A6000, 5070Ti)」且「任務落後」，才允許一次跑 2 個 epoch 趕進度
    #             dynamic_interval = self.cfg.interval_check
    #         else:
    #             # 情境 C：沒有落後 (領先群) 或是 CPU 節點，維持 1 個 epoch 頻繁審查以利突變
    #             dynamic_interval = max(1, self.cfg.interval_check // 2)
                
    #         epochs_to_run = max(1, min(self.cfg.stop_epochs - s.epoch, dynamic_interval))
            
    #         results.append((s.id, copy.deepcopy(s), epochs_to_run))

    def get_next_trial(self, worker_id: int) -> list[tuple[int, LoRATrialState, int]] | None:
        if worker_id >= len(self.resource): return None
        res_info = self.resource[worker_id]
        is_gpu = res_info["GPU"] > 0

        # ======== 【修正重點 1：將 opts 提前定義】 ========
        opts = self.cfg.batch_size_options 
        max_ep_current = max(s.epoch for s in self.states) if self.states else 0
        # ===============================================

        # ======== 【修正重點 2：精準攔截 CPU 的「晚期淘汰」】 ========
        # 加入 max_ep_current 的雙重判斷：只要領先群進度超過 90% (例如超過 27 圈)，
        # 就算 finish_count 是 0，依然強制進入晚期，徹底拒絕 CPU！
        is_late_stage = (
            # (self.finish_count / self.cfg.hyper_num) > self.cfg.late_stage_threshold or
            (max_ep_current / self.cfg.stop_epochs) >= self.cfg.late_stage_threshold
        )
        if is_late_stage and not is_gpu:
            return None
        
        remaining_unfinished_trials = self.cfg.hyper_num - self.finish_count
        is_sprint_mode = remaining_unfinished_trials <= self.total_gpu_nodes

        # 基本資格審查
        eligible_trials = []
        for state in self.states:
            if state.epoch >= self.cfg.stop_epochs or state.accuracy >= self.cfg.stop_acc: continue
            if state.resource_id != -1: continue 
            if not is_gpu and state.last_worker_id == worker_id and state.consecutive_runs >= self.cfg.consecutive_run_limit:
                continue
            eligible_trials.append(state)

        if not eligible_trials: return None

        # max_ep_current = max(s.epoch for s in self.states) if self.states else 0
        valid_accs = [s.accuracy for s in self.states if s.accuracy > 0]
        min_acc = min(valid_accs) if valid_accs else 0.0

        # ======== 【修正重點 2：移除 GPU 速度排名，改為先到先拿最落後 trial】 ========
        if is_gpu:
            chunk_size = 1 
            
            # 將候選 Trial 依照 Epoch 升序排列 (Epoch 0 最落後，排在 index 0)
            eligible_trials.sort(key=lambda s: s.epoch) 

            # 不管這個 Worker 的速度或閒置狀態排名，先發出請求的直接拿最落後的 Trial
            selected_states = [eligible_trials[0]]

        # if is_gpu:
        #     chunk_size = 1 
            
        #     # 1. 找出「目前也處於閒置狀態」且擁有 GPU 的所有 Worker ID
        #     # 加上 worker_id 確保自己一定在清單內
        #     idle_gpu_ids = self.resource_status["idle"] | {worker_id}
            
        #     # 2. 從總資源表取出這些閒置 GPU 的詳細資訊
        #     idle_gpu_resources = [r for r in self.resource if r["id"] in idle_gpu_ids and r["GPU"] > 0]
            
        #     # 3. 對「閒置中」的 GPU 進行速度排序 (speed 越小代表越快)
        #     # 沒跑過的 (speed=0) 設定 9999 排在最後
        #     idle_gpu_resources.sort(key=lambda r: r["speed"] if r["speed"] > 0 else 9999)
            
        #     # 4. 找出目前這個 worker_id 在「閒置組」中的排名 (my_rank=0 代表目前閒置者中最快)
        #     try:
        #         my_rank = [r["id"] for r in idle_gpu_resources].index(worker_id)
        #     except ValueError:
        #         my_rank = 0

        #     # 5. 將候選 Trial 依照 Epoch 升序排列 (Epoch 0 最落後，排在 index 0)
        #     eligible_trials.sort(key=lambda s: s.epoch) 

        #     # 6. 執行「最快領最慢」的貪婪分配
        #     # 如果我是閒置中最快的 (my_rank=0)，我一定領最落後的 (eligible_trials[0])
        #     # 如果我是唯一閒置的，我排名一定是 0，我也會領最落後的
        #     target_idx = min(my_rank, len(eligible_trials) - 1)
        #     selected_states = [eligible_trials[target_idx]]
            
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
                if s.hps.batch_size <= allowed_max_batch and (max_ep_current - s.epoch) <= 3
            ]
            
            if cpu_eligible:
                cpu_eligible.sort(key=lambda s: (s.hps.batch_size, -s.epoch))
                selected_states = cpu_eligible[:chunk_size]
            else:
                return None 
        # =========================================================

        # ======== 【後續動態 Epoch 計算邏輯保持不變】 ========
        results = []
        for s in selected_states:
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
                    # 如果這張卡跑一個 epoch 的時間比平均值長 (即比較慢)，判定為弱
                    if res_info["speed"] > avg_speed * 1.2:
                        is_weak_gpu = True
                        
                remaining_epochs = self.cfg.stop_epochs - s.epoch
                if is_sprint_mode:
                    s.hps.batch_size = opts[-1] # 此處現在可以正常抓到 opts
                    interval_duration = remaining_epochs # 衝刺到底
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
                if 0 < (remaining_epochs - interval_duration) < self.cfg.interval_check:
                    interval_duration = remaining_epochs
                epochs_to_run = max(1, min(remaining_epochs, interval_duration))
            else:
                interval_duration = max(1, self.cfg.interval_check // 2)
                epochs_to_run = max(1, min(self.cfg.stop_epochs - s.epoch, interval_duration))


            if not self.cfg.lora_switch:    
                s.use_lora = False
                s.resource_id = worker_id
            else:
                # LoRA 判斷
                s.use_lora = self._should_use_lora(s)

                # 依據你的策略，這裡可以寫 False (不給弱卡跑) 或 True (強迫弱卡跑省力模式)
                # if is_weak_gpu:
                #     s.use_lora = True

                if is_late_stage:
                    s.use_lora = False

                if s.lora_consecutive_count >= 2: s.use_lora = False
                if s.use_lora: s.lora_consecutive_count += 1
                else: s.lora_consecutive_count = 0
            
                s.resource_id = worker_id
                if s.last_worker_id == worker_id: s.consecutive_runs += 1
                else: s.consecutive_runs = 1
            
            results.append((s.id, copy.deepcopy(s), epochs_to_run))
        
        self.resource_status["idle"].discard(worker_id)
        self.resource_status["running"].add(worker_id)
        res_info["used"] += 1
        return results
    
    def _should_use_lora(self, state: LoRATrialState) -> bool:
        
        # 1. 最基礎防呆 (起步階段絕對不用 LoRA，建立良好全參數底子)
        if self.max_epoch == 0 or state.epoch == 0 :
            return False

        # ======== [ 優先級最高：高分畢業門檻 (Capacity Unlocking) ] ========
        # 只要達到精細雕琢期，絕對不開 LoRA (即使它 Epoch 嚴重落後也不開！)
        if state.accuracy >= getattr(self.cfg, "lora_disable_threshold", 0.8):
            return False
        # =========================================================

        # 2. 絕對救援機制 (既然你分數沒到 0.8，但 Epoch 落後太多，就開 LoRA 趕火車)
        lag_ratio = (self.max_epoch - state.epoch) / self.max_epoch
        if lag_ratio >= getattr(self.cfg, "lag_ratio_threshold", 0.3):
            return True

        # 3. 爛蘋果防呆 (針對 SST-2 二元分類，瞎猜是 0.5)
        # 如果連 0.55 都不到，代表模型根本沒學到東西，用全參數打底比較穩
        if state.accuracy <= 0.1:
            return False

        # 4. 常規相對邏輯 (既然你介於 55% ~ 80% 之間，我們看相對差距)
        # 如果全班最高分也才 60% 出頭，大家都在撞牆期，改用 Epoch 落後來判定
        if self.max_acc < 0.6: 
            return (self.max_epoch - state.epoch) > getattr(self.cfg, "lora_epoch_lag", 2)
        
        # 如果最高分已經拉開差距，分數低於標準的就開 LoRA 追趕
        return state.accuracy < (self.max_acc * getattr(self.cfg, "lora_acc_threshold_ratio", 0.95))

    # def _should_use_lora(self, state: LoRATrialState) -> bool:
    #     # 1. 最基礎防呆
    #     if self.max_epoch == 0 or state.epoch == 0: 
    #         return False

    #     # 2. 絕對救援機制 (不管你幾分，落後太多就開 LoRA 趕火車)
    #     lag_ratio = (self.max_epoch - state.epoch) / self.max_epoch
    #     if lag_ratio >= self.cfg.lag_ratio_threshold:
    #         return True

    #     # 3. 爛蘋果防呆 (連 10% 都不到，乖乖去全參數打底)
    #     if state.accuracy <= 0.1:
    #         return False

    #     # ======== [ 新增：高分畢業門檻 (Capacity Unlocking) ] ========
    #     # 如果模型已經達到 60% (0.6) 以上的準確率，代表它進入了精細雕琢期。
    #     # 強制解除 LoRA 外掛，釋放完整的模型容量 (Model Capacity) 來衝刺高分！
    #     if state.accuracy >= getattr(self.cfg, "lora_disable_threshold", 0.6):
    #         return False
    #     # =========================================================

    #     # 4. 常規相對邏輯 (既然你介於 10% ~ 60% 之間，我們就看你跟第一名的差距)
    #     if self.max_acc < 0.2: 
    #         return (self.max_epoch - state.epoch) > self.cfg.lora_epoch_lag
        
    #     return state.accuracy < (self.max_acc * self.cfg.lora_acc_threshold_ratio)

    def report_results(self, worker_id: int, results: list[dict], release_worker: bool = True):
        res_info = self.resource[worker_id]
        current_elapsed_time = time.time() - self.start_time
        
        for r in results:
            tid = r["id"]
            s = self.states[tid]
            s.accuracy = r["accuracy"]
            s.epoch += r["epochs_run"]
            s.run_time += r["run_time"]
            s.checkpoint = r["checkpoint"]
            s.was_lora_last_time = r["use_lora"]
            s.resource_id = -1
            s.last_worker_id = worker_id
            
            if s.accuracy > self.best_accuracy_so_far: self.best_accuracy_so_far = s.accuracy
            self.max_acc = max(self.max_acc, s.accuracy)
            self.max_epoch = max(self.max_epoch, s.epoch)
            
            # CSV Log
            with open(self.csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([current_elapsed_time, tid, s.epoch, s.accuracy, self.best_accuracy_so_far])
            
            # New Communication Cost Log
            with open(self.comm_csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    current_elapsed_time,
                    tid,
                    worker_id,
                    r.get("wait_task_time", 0),
                    r.get("download_weight_time", 0),
                    r.get("upload_weight_time", 0),
                    r.get("actual_train_time", 0),
                    r["epochs_run"]
                ])
            
            if s.epoch >= self.cfg.stop_epochs or s.accuracy >= self.cfg.stop_acc:
                self.finish_count += 1
                s.resource_id = TRIAL_COMPLETED
            
            # ======== 【修改：Speed 速度正規化 (Normalized Speed)】 ========
            # 因為 PBT 會動態改變 Batch Size，單純用 Epoch 算時間不公平。
            # 改為計算「處理每 1000 筆樣本的時間」，這樣算力強的硬體即使扛大 Batch Size，速度指標依然會是最快的。
            batch_size = s.hps.batch_size
            epochs_run = r["epochs_run"]
            
            if batch_size * epochs_run > 0:
                # 速度定義 = (執行時間 / 處理的總 Batch 數量) * 1000
                normalized_speed = (r["run_time"] / (batch_size * epochs_run)) * 1000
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
        upper_bound_vals = q[-num:]
        
        s = self.states[tid]
        if s.accuracy <= lower_bound:
            # ================= [ 第一件事：擴大基因庫 (前 75%) ] =================
            # 找出排名前 75% 的基準線 (也就是贏過最底層 25% 的分數)
            upper_bound_val_75 = np.percentile(accs, 25) 
            eligible_best = [st for st in self.states if st.accuracy >= upper_bound_val_75]
            
            # 從這 75% 的好學生中隨機挑選一位作為學習對象
            best = self.rng.choice(eligible_best)

            # ================= [ 第二件事：傳遞舊大腦 (最關鍵！) ] =================
            # 1. 領出好學生的大腦
            actual_ckpt = ray.get(best.checkpoint)
            
            # 2. 複製一份一模一樣的 (包含權重 + 滿滿的 Optimizer 歷史動量！)
            new_ckpt = copy.deepcopy(actual_ckpt)
            
            # 3. 存進 Ray，把全新的專屬號碼牌交給落後者
            s.checkpoint = ray.put(new_ckpt)

            # ================= [ 第三件事：不過度突變 (50% 穩定機率) ] =================
            opts = self.cfg.batch_size_options
            
            if self.rng.random() < 0.25:
                # 25% 機率：大洗牌 (Resample)，完全從設定邊界隨機抽樣
                s.hps.lr_full = self.rng.uniform(1e-4, 1e-1)
                s.hps.lr_lora = self.rng.uniform(1e-4, 2e-1)
                s.hps.momentum = self.rng.uniform(1e-4, 1.0)
                s.hps.weight_decay = self.rng.uniform(1e-7, 1e-6)
                s.hps.batch_size = int(self.rng.choice(opts))
            else:
                # 75% 機率：繼承好學生的基因，並進行微調 (Perturb)
                s.hps = copy.deepcopy(best.hps)
                for attr in ["lr_full", "lr_lora", "momentum", "weight_decay"]:
                    # 【核心修改】：加入兩個 1.0，讓參數有 50% 機率完美保留好學生的數值！
                    mul = self.rng.choice([0.8, 1.2, 1.0, 1.0])
                    setattr(s.hps, attr, getattr(s.hps, attr) * mul)
                
                # Batch Size 也比照辦理：50% 機率不變，50% 機率平移一格
                if self.rng.choice([True, False]): 
                    try:
                        curr_idx = opts.index(s.hps.batch_size)
                    except ValueError:
                        curr_idx = len(opts) // 2
                    
                    shift = int(self.rng.choice([-1, 1])) 
                    new_idx = max(0, min(len(opts) - 1, curr_idx + shift))
                    s.hps.batch_size = opts[new_idx]

            # ================= [ 善後工作 ] =================
            # 重置這個 Trial 的連勝/連敗計數器，並增加系統的總突變次數
            s.consecutive_runs = 0
            s.lora_consecutive_count = 0
            self.perturbs += 1

    def is_finish(self): return self.finish_count >= self.cfg.hyper_num
    def get_status(self): return self.states, self.resource, self.perturbs, self.start_time, self.finish_count
