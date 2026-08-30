from pathlib import Path
import socket
import time
import ray
import torch
import gc
from torch import optim
from ray.actor import ActorHandle
from transformers import AutoTokenizer
from datasets import load_dataset

from .models import get_model, get_lora_config
from .data_loaders import get_data_loaders
from .tasks import train_iterations, evaluate
from .utils.config import LoRAConfig
from .utils.dataclass import Checkpoint, _move_to_cpu

from peft import get_peft_model
from datasets import load_from_disk

@ray.remote
class LoRAWorker:
    def __init__(self, worker_id: int, manager: ActorHandle, cfg: LoRAConfig, cpu: float, gpu: float):
        self.worker_id = worker_id
        self.manager = manager
        self.cfg = cfg
        self.device = torch.device("cuda" if gpu > 0 and torch.cuda.is_available() else "cpu")
        self.num_workers = 4 if self.device.type == 'cuda' else 0

        data_dir = self.cfg.dataset_path
        if not data_dir.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
        # self.tokenizer = AutoTokenizer.from_pretrained("google/mobilebert-uncased")
        # self.dataset = load_dataset("glue", "sst2", cache_dir=str(data_dir))
        
        # 🚀 關鍵修改：直接讀取硬碟上的 Tokenized 資料
        tokenized_path = Path(cfg.dataset_path) / "tokenized_sst2"
        # 💡 解決問題一：如果這台機器沒發現預處理資料，就地跑一次 (每台機器只會跑一次)
        if not tokenized_path.exists():
            print(f"⚠️ Worker {worker_id} 在機器 {socket.gethostname()} 找不到預處理資料，正在現地執行 Tokenization...")
            from datasets import load_dataset
            raw_dataset = load_dataset("glue", "sst2", cache_dir=str(cfg.dataset_path))
            tokenizer = AutoTokenizer.from_pretrained("google/mobilebert-uncased")
            def tok_fn(x): return tokenizer(x["sentence"], truncation=True, max_length=128)
            processed = raw_dataset.map(tok_fn, batched=True)
            processed = processed.remove_columns(["sentence", "idx"]).rename_column("label", "labels")
            processed.set_format("torch")
            processed.save_to_disk(str(tokenized_path))

        self.dataset = load_from_disk(str(tokenized_path))
        
        # 雖然資料處理好了，但 DataCollator 還是需要 tokenizer 對象
        self.tokenizer = AutoTokenizer.from_pretrained("google/mobilebert-uncased")
        
        # 🔴 關鍵修正 4：關閉 DataLoader 的 num_workers，並限制 PyTorch 內部 Thread
        # self.num_workers = max(1, int(cpu) - 1) 
        
        # 避免 CPU 執行緒爆炸 (Thrashing) 導致假死
        cpu_threads = max(1, int(cpu))
        torch.set_num_threads(cpu_threads)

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
            for i, (tid, state, iterations_to_run) in enumerate(batch):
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
                
                # 為了保險，建議全部寫出參數名稱 (Keyword Arguments)
                train_loader, test_loader = get_data_loaders(
                    batch_size=hps.batch_size, 
                    tokenizer=self.tokenizer, 
                    tokenized_dataset=self.dataset,
                    num_workers=self.num_workers, 
                    pin_memory=(self.device.type == 'cuda')
                )
                
                model = get_model(hps.model_type)
                # 載入模型權重
                model.load_state_dict(actual_ckpt.model_state_dict)
                
                if state.use_lora:
                    model = get_peft_model(model, get_lora_config(model, self.cfg, rank=hps.lora_r))
                
                model.to(self.device)
                
                
                # ======== 【這時候才正式誕生 Optimizer】 ========
                # 改用 AdamW，並將 momentum 映射到 beta1
                optimizer = optim.AdamW(
                    model.parameters(), 
                    lr=curr_lr, 
                    betas=(hps.momentum, 0.999), # 將原本的 momentum 當作 beta1 突變
                    weight_decay=hps.weight_decay
                )
                
                # 🔴 關鍵修正：檢查架構是否完全一致 (包含 LoRA Rank)
                arch_unchanged = (
                    state.use_lora == actual_ckpt.use_lora and 
                    (not state.use_lora or hps.lora_r == actual_ckpt.lora_r)
                )

                if arch_unchanged:
                    try: 
                        # 如果架構沒變，就繼承歷史動量 (舊大腦)
                        optimizer.load_state_dict(actual_ckpt.optimizer_state_dict)
                    except: 
                        print(f"WARN: Trial {tid}: Unexpected Optimizer mismatch. Re-initializing.")
                else:
                    reason = "switched architecture" if state.use_lora != actual_ckpt.use_lora else f"changed LoRA rank ({actual_ckpt.lora_r} -> {hps.lora_r})"
                    print(f"INFO: Trial {tid} {reason}. Optimizer cleanly reset.")

                # ======== 【Device 同步邏輯】 ========
                # 把 Optimizer 裡面的狀態（例如動量的緩存）推到對應的 Device（GPU 或 CPU）
                for opt_state in optimizer.state.values():
                    for k, v in opt_state.items():
                        if isinstance(v, torch.Tensor): 
                            opt_state[k] = v.to(self.device)
                # ==========================================

                # ======== 【確保新基因生效】 ========
                # 不管剛才是繼承舊大腦還是換了新大腦，都在訓練前強制套用最新的 PBT 超參數
                for pg in optimizer.param_groups:
                    pg['lr'] = curr_lr
                    pg['betas'] = (hps.momentum, 0.999)
                    pg['weight_decay'] = hps.weight_decay
                    
                    # ⚠️ 補上這行：確保 AdamW 必備的 eps 不會因為奇怪的原因不見
                    if 'eps' not in pg:
                        pg['eps'] = 1e-8
                # 在 run() 方法中的訓練循環內：
                print(f"Worker {self.worker_id} starting Trial {tid} for {iterations_to_run} iterations.")
                
                # 計算實際訓練時間 (扣除準備工作)
                t_train_start = time.time()
                # Train
                train_iterations(model, optimizer, train_loader, self.device, iterations_to_run)
                
                acc = evaluate(model, test_loader, self.device)
                t_train_end = time.time()
                actual_train_time = t_train_end - t_train_start
                
                if state.use_lora: model = model.merge_and_unload()
                model.to('cpu')
                
                # 3. 測量「上傳權重時間」 (Weight Upload Time)
                t_ul_start = time.time()
                ckpt = Checkpoint(
                    model_state_dict=_move_to_cpu(model.state_dict()), 
                    optimizer_state_dict=_move_to_cpu(optimizer.state_dict()),
                    lora_r=hps.lora_r if state.use_lora else 0,
                    use_lora=state.use_lora
                )
                
                # ======== 【上傳到 Ray 記憶體庫，只把號碼牌傳回去】 ========
                ckpt_ref = ray.put(ckpt)
                t_ul_end = time.time()
                upload_weight_time = t_ul_end - t_ul_start
                
                # ======== 【修改：單筆封裝並即時發送給 Server】 ========
                single_result = {
                    "id": tid, "accuracy": acc, "iterations_run": iterations_to_run,
                    "run_time": time.time() - start_time, 
                    "checkpoint": ckpt_ref,
                    "use_lora": state.use_lora,
                    # 新增通訊成本記錄
                    "wait_task_time": wait_task_time,
                    "download_weight_time": download_weight_time,
                    "upload_weight_time": upload_weight_time,
                    "actual_train_time": actual_train_time
                }
                
                # 判斷這是不是 chunk 中的最後一個 trial
                is_last = (i == len(batch) - 1)
                
                # 即時回報，且只有最後一筆才會讓 Manager 把 Worker 釋放 (release_worker=is_last)
                self.manager.report_results.remote(self.worker_id, [single_result], release_worker=is_last)
                
                # 為了讓本次回報精準，因為這是一個非同步呼叫，我們印出供觀察
                print(f"Worker {self.worker_id} Trial {tid} Comm Times: Wait={wait_task_time:.3f}s, DL={download_weight_time:.3f}s, UL={upload_weight_time:.3f}s, Train={actual_train_time:.3f}s")
                # ===========================================================
                
                # ======== 【強制釋放 GPU 記憶體】 ========
                del model
                del optimizer
                del train_loader
                del test_loader
                
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                #     torch.cuda.ipc_collect() # 針對多進程共享的快取清理
                
                # gc.collect() # 強制 Python 執行垃圾回收
                # ============================================
            
            # 移除原本迴圈外的 self.manager.report_results.remote(self.worker_id, results)