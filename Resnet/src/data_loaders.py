from pathlib import Path
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader

def get_data_loaders(model_type: str, batch_size: int, data_dir: Path, num_workers: int = 0, pin_memory: bool = False):
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
    
    if model_type == "resnet-18":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
        train_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True,
                                              transform=transforms.Compose([
                                                  transforms.RandomCrop(32, padding=4),
                                                  transforms.RandomHorizontalFlip(),
                                                  transforms.ToTensor(),
                                                  transforms.Normalize(mean, std),
                                              ]))
        test_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True,
                                             transform=transforms.Compose([
                                                 transforms.ToTensor(),
                                                 transforms.Normalize(mean, std),
                                             ]))
    elif model_type == "resnet-50":
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        train_ds = torchvision.datasets.CIFAR100(root=data_dir, train=True, download=True,
                                               transform=transforms.Compose([
                                                   transforms.RandomCrop(32, padding=4),
                                                   transforms.RandomHorizontalFlip(),
                                                   transforms.ToTensor(),
                                                   transforms.Normalize(mean, std),
                                               ]))
        test_ds = torchvision.datasets.CIFAR100(root=data_dir, train=False, download=True,
                                              transform=transforms.Compose([
                                                  transforms.ToTensor(),
                                                  transforms.Normalize(mean, std),
                                              ]))
    else:
        raise ValueError(f"Unknown model type for data loader: {model_type}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, test_loader
