import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding # ⚠️ 加上 DataCollatorWithPadding
from datasets import load_dataset

os.environ["TOKENIZERS_PARALLELISM"] = "false" 

def get_data_loaders(batch_size: int, tokenizer, tokenized_dataset, num_workers: int = 0, pin_memory: bool = True):
    """
    接收已經預處理好（Pre-tokenized）的 dataset，只負責建立 DataLoader。
    """
    
    # 1. 依然需要 DataCollator，因為它負責在 Batch 裡面動態補零 (Padding)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # 2. 直接建立 Train Loader
    train_loader = DataLoader(
        tokenized_dataset["train"], 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True,
        collate_fn=data_collator # 🚀 這是縮短時間的關鍵，動態長度對齊
    )
    
    # 3. 直接建立 Test (Validation) Loader
    test_loader = DataLoader(
        tokenized_dataset["validation"], 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True,
        collate_fn=data_collator
    )
    
    return train_loader, test_loader

# def get_data_loaders(model_type: str, batch_size: int, tokenizer: AutoTokenizer, dataset: Dataset, num_workers: int = 0, pin_memory: bool = False):

    
#     if model_type == "mobilebert":
#         # 載入對應的 Tokenizer

        
#         def tokenize_function(examples):
#             # ⚠️ 修改這裡：拿掉 padding="max_length"
#             return tokenizer(examples["sentence"], truncation=True, max_length=128)
            
#         tokenized_datasets = dataset.map(tokenize_function, batched=True)
#         tokenized_datasets = tokenized_datasets.remove_columns(["sentence", "idx"])
#         tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
#         tokenized_datasets.set_format("torch")
        
#         # ⚠️ 新增這裡：使用動態 DataCollator
#         data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        
#         # ⚠️ 在 DataLoader 中加入 collate_fn
#         train_loader = DataLoader(
#             tokenized_datasets["train"], 
#             batch_size=batch_size, 
#             shuffle=True, 
#             num_workers=num_workers, 
#             pin_memory=pin_memory,
#             collate_fn=data_collator
#         )
#         test_loader = DataLoader(
#             tokenized_datasets["validation"], 
#             batch_size=batch_size, 
#             shuffle=False, 
#             num_workers=num_workers, 
#             pin_memory=pin_memory,
#             collate_fn=data_collator
#         )
        
#         return train_loader, test_loader
#     else:
#         raise ValueError(f"Unknown model type for data loader: {model_type}")

# def get_data_loaders(model_type: str, batch_size: int, data_dir: Path, num_workers: int = 0, pin_memory: bool = False):
#     if not data_dir.exists():
#         data_dir.mkdir(parents=True, exist_ok=True)
    
#     if model_type == "mobilebert":
#         tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        
#         # ⚠️ 【關鍵修改 2】：載入 MNLI 資料集
#         dataset = load_dataset("glue", "mnli", cache_dir=str(data_dir))
        
#         def tokenize_function(batch: dict):
#             # ⚠️ 【關鍵修改 3】：同時傳入 premise 和 hypothesis 兩個欄位
#             return tokenizer(
#                 batch["premise"],
#                 batch["hypothesis"],
#                 padding="max_length",
#                 truncation=True,
#                 max_length=128
#             )
            
#         tokenized_datasets = dataset.map(
#             tokenize_function, 
#             batched=True,
#             # ⚠️ 【關鍵修改 4】：移除不需要的文字欄位
#             remove_columns=["premise", "hypothesis", "idx"] 
#         )
        
#         tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
        
#         # ⚠️ 【關鍵修改 5】：必須加入 token_type_ids 讓 BERT 知道哪邊是第一句、哪邊是第二句
#         tokenized_datasets.set_format(
#             type="torch",
#             columns=["input_ids", "attention_mask", "token_type_ids", "labels"] 
#         )

#         # 只取前 20,000 筆資料來訓練，加速 PBT 演化週期
#         # small_train_dataset = tokenized_datasets["train"].select(range(20000))
        
#         train_loader = DataLoader(
#             # small_train_dataset,
#             tokenized_datasets["train"], 
#             batch_size=batch_size, 
#             shuffle=True, 
#             num_workers=num_workers, 
#             pin_memory=pin_memory
#         )
        
#         # ⚠️ 【關鍵修改 6】：MNLI 的驗證集我們選擇 validation_matched
#         test_loader = DataLoader(
#             tokenized_datasets["validation_matched"], 
#             batch_size=batch_size, 
#             shuffle=False, 
#             num_workers=num_workers, 
#             pin_memory=pin_memory
#         )
        
#         return train_loader, test_loader
#     else:
#         raise ValueError(f"Unknown model type for data loader: {model_type}")