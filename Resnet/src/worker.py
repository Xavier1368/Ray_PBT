import time
import ray
import torch
from torch import optim
from ray.actor import ActorHandle

from .models import get_model, get_lora_config
from .data_loaders import get_data_loaders
from .tasks import train_one_epoch, evaluate
from .utils.config import LoRAConfig
from .utils.dataclass import Checkpoint, _move_to_cpu

from peft import get_peft_model

@ray.remote
class LoRAWorker:
    def __init__(self, worker_id: int, manager: ActorHandle, cfg: LoRAConfig, cpu: float, gpu: float):
        self.worker_id = worker_id
        self.manager = manager
        self.cfg = cfg
        self.device = torch.device("cuda" if gpu > 0 and torch.cuda.is_available() else "cpu")
        self.num_workers = 4 if self.device.type == 'cuda' else 0

    def run(self):
        while True:
            # 1. 測量「等待任務時間」 (Task Wait Time)
            t_wait_start = time.time()
            batch = ray.get(self.manager.get_next_trial.remote(self.worker_id))
            t_wait_end = time.time()
            wait_task_time = t_wait_end - t_wait_start

            if batch is None:
                if ray.get(self.manager.is_finish.remote()): break
                time.sleep(1); continue
            
            # ======== 【修改：加上 enumerate 取得 index】 ========
            for i, (tid, state, epochs_to_run) in enumerate(batch):
                start_time = time.time()
                hps = state.hps
                curr_lr = hps.get_current_lr(state.use_lora)
                
                # 2. 測量「下載權重時間」 (Weight Download Time)
                t_dl_start = time.time()
                # ======== 【憑號碼牌把真實的 Checkpoint 領出來】 ========
                actual_ckpt = ray.get(state.checkpoint)
                t_dl_end = time.time()
                download_weight_time = t_dl_end - t_dl_start
                # ===========================================================
                
                train_loader, test_loader = get_data_loaders(hps.model_type, hps.batch_size, self.cfg.dataset_path, 
                                                             num_workers=self.num_workers, pin_memory=(self.device.type == 'cuda'))
                
                model = get_model(hps.model_type)
                # 載入模型權重
                model.load_state_dict(actual_ckpt.model_state_dict)
                
                if state.use_lora:
                    model = get_peft_model(model, get_lora_config(model, self.cfg))
                
                model.to(self.device)
                
                # ======== 【這時候才正式誕生 Optimizer】 ========
                optimizer = optim.SGD(model.parameters(), lr=curr_lr, momentum=hps.momentum, weight_decay=hps.weight_decay)
                
                if state.use_lora == state.was_lora_last_time:
                    try: 
                        # 如果架構沒變，就繼承歷史動量 (舊大腦)
                        optimizer.load_state_dict(actual_ckpt.optimizer_state_dict)
                    except: 
                        print(f"WARN: Trial {tid}: Unexpected Optimizer mismatch. Re-initializing.")
                else:
                    print(f"INFO: Trial {tid} switched architecture. Optimizer cleanly reset.")

                # ======== 【Device 同步邏輯】 ========
                for opt_state in optimizer.state.values():
                    for k, v in opt_state.items():
                        if isinstance(v, torch.Tensor): 
                            opt_state[k] = v.to(self.device)
                # ==========================================

                # ======== 【確保新基因生效】 ========
                for pg in optimizer.param_groups:
                    pg['lr'] = curr_lr
                    pg['momentum'] = hps.momentum
                    pg['weight_decay'] = hps.weight_decay
                
                # 計算實際訓練時間 (扣除準備工作)
                t_train_start = time.time()
                # Train
                train_one_epoch(model, optimizer, train_loader, self.device, epochs_to_run)
                
                acc = evaluate(model, test_loader, self.device)
                t_train_end = time.time()
                actual_train_time = t_train_end - t_train_start
                
                if state.use_lora: model = model.merge_and_unload()
                model.to('cpu')
                
                # 3. 測量「上傳權重時間」 (Weight Upload Time)
                t_ul_start = time.time()
                ckpt = Checkpoint(model_state_dict=_move_to_cpu(model.state_dict()), 
                                 optimizer_state_dict=_move_to_cpu(optimizer.state_dict()))
                
                # ======== 【上傳到 Ray 記憶體庫，只把號碼牌傳回去】 ========
                ckpt_ref = ray.put(ckpt)
                t_ul_end = time.time()
                upload_weight_time = t_ul_end - t_ul_start
                
                # ======== 【修改：單筆封裝並即時發送給 Server】 ========
                single_result = {
                    "id": tid, "accuracy": acc, "epochs_run": epochs_to_run,
                    "run_time": time.time() - start_time, 
                    "checkpoint": ckpt_ref,
                    "use_lora": state.use_lora,
                    "wait_task_time": wait_task_time,
                    "download_weight_time": download_weight_time,
                    "upload_weight_time": upload_weight_time,
                    "actual_train_time": actual_train_time
                }
                
                # 判斷這是不是 chunk 中的最後一個 trial
                is_last = (i == len(batch) - 1)
                
                # 即時回報，且只有最後一筆才會讓 Manager 把 Worker 釋放 (release_worker=is_last)
                self.manager.report_results.remote(self.worker_id, [single_result], release_worker=is_last)
                # ===========================================================
                
                # ======== 【強制釋放 GPU 記憶體】 ========
                del model
                del optimizer
                del train_loader
                del test_loader
                
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                # ============================================
            
            # 移除原本迴圈外的 self.manager.report_results.remote(self.worker_id, results)