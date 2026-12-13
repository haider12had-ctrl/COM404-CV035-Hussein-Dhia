import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from medmnist import OCTMNIST
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import (
    CLASS_NAMES,
    BaselineCNN,
    PretrainedResNet18,
    count_trainable_params,
)


SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class OCTTensorDataset(Dataset):
    """Fast in-memory tensor wrapper around MedMNIST OCTMNIST splits."""

    def __init__(self, split: str, data_dir: str = "data", augment: bool = False):
        ds = OCTMNIST(split=split, download=True, root=data_dir)
        # Store as (N, 1, 28, 28) uint8 -> convert to float [0, 1] once
        self.images = torch.from_numpy(ds.imgs).unsqueeze(1).float().div_(255.0)
        self.labels = torch.from_numpy(ds.labels.flatten()).long()
        self.augment = augment

        if augment:
            self.aug_transform = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=10),
                    transforms.RandomAffine(degrees=0, translate=(0.06, 0.06)),
                ]
            )
        else:
            self.aug_transform = None

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.aug_transform is not None:
            # Geometric augmentation on [0, 1] scale so zero-padding stays black
            img = self.aug_transform(img)
        # Normalize to [-1, 1]
        img = (img - 0.5) / 0.5
        return img, self.labels[idx]


def compute_smoothed_class_weights(labels: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float()
    total = counts.sum()
    # Square-root inverse frequency balances rare classes (Drusen, DME) smoothly
    weights = torch.sqrt(total / (num_classes * counts))
    weights = weights / weights.mean()
    return weights


@torch.no_grad()
def evaluate_split(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_probs = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)

        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_correct += (preds == targets).sum().item()
        total_samples += bs
        all_probs.append(probs.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    macro_auc = float(roc_auc_score(targets_np, probs_np, multi_class="ovr", average="macro"))
    return avg_loss, avg_acc, macro_auc


def train_experiment(
    exp_name: str,
    model_type: str,
    augment: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    checkpoint_path: Path,
    history_path: Path,
    data_dir: str = "data",
    seed: int = SEED,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print(f"Starting {exp_name}")
    print(f"  Model: {model_type} | Augment: {augment} | Epochs: {epochs} | BS: {batch_size} | LR: {lr} | Device: {device}")

    train_ds = OCTTensorDataset(split="train", data_dir=data_dir, augment=augment)
    val_ds = OCTTensorDataset(split="val", data_dir=data_dir, augment=False)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)

    if model_type == "baseline_cnn":
        model = BaselineCNN(num_classes=len(CLASS_NAMES)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        step_per_batch = False
    elif model_type == "resnet18":
        model = PretrainedResNet18(num_classes=len(CLASS_NAMES), pretrained=True).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.2,
        )
        step_per_batch = True
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    trainable_params = count_trainable_params(model)
    print(f"  Trainable parameters: {trainable_params:,}")

    class_weights = compute_smoothed_class_weights(train_ds.labels, num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    history = {
        "experiment": exp_name,
        "model_type": model_type,
        "augment": augment,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "trainable_params": trainable_params,
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_auc": [],
        "epoch_seconds": [],
    }

    best_val_auc = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        running_correct = 0
        total_train = 0

        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            if step_per_batch:
                scheduler.step()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            running_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_train += bs

        if not step_per_batch:
            scheduler.step()

        train_loss = running_loss / total_train
        train_acc = running_correct / total_train
        val_loss, val_acc, val_auc = evaluate_split(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_auc"].append(round(val_auc, 5))
        history["epoch_seconds"].append(round(elapsed, 2))

        marker = ""
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_type": model_type,
                    "augment": augment,
                    "val_acc": val_acc,
                    "val_macro_auc": val_auc,
                    "trainable_params": trainable_params,
                    "state_dict": model.state_dict(),
                },
                checkpoint_path,
            )
            marker = " [BEST SAVED]"

        print(
            f"  Epoch {epoch:02d}/{epochs:02d} ({elapsed:5.1f}s) | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Macro-AUC: {val_auc:.4f}{marker}",
            flush=True,
        )

    history["best_epoch"] = best_epoch
    history["best_val_macro_auc"] = round(best_val_auc, 5)

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved history -> {history_path} | Best checkpoint -> {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description="Train CV-035 OCTMNIST models.")
    parser.add_argument(
        "--exp",
        choices=["all", "1", "2", "3"],
        default="all",
        help="Which experiment to run (1=BaselineCNN, 2=ResNet18, 3=ResNet18+Aug, all=1,2,3).",
    )
    parser.add_argument("--epochs-cnn", type=int, default=8, help="Epochs for BaselineCNN (Exp 1).")
    parser.add_argument("--epochs-resnet", type=int, default=5, help="Epochs for PretrainedResNet18 (Exp 2 & 3).")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    args = parser.parse_args()

    os.chdir(ROOT_DIR)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    experiments = {
        "1": dict(
            exp_name="Experiment 1: BaselineCNN (Scratch, No Aug)",
            model_type="baseline_cnn",
            augment=False,
            epochs=args.epochs_cnn,
            batch_size=args.batch_size,
            lr=1e-3,
            checkpoint_path=Path("checkpoints/baseline_cnn_best.pth"),
            history_path=Path("results/baseline_cnn_history.json"),
        ),
        "2": dict(
            exp_name="Experiment 2: PretrainedResNet18 (Fine-Tuned, No Aug)",
            model_type="resnet18",
            augment=False,
            epochs=args.epochs_resnet,
            batch_size=args.batch_size,
            lr=5e-4,
            checkpoint_path=Path("checkpoints/resnet18_no_aug_best.pth"),
            history_path=Path("results/resnet18_no_aug_history.json"),
        ),
        "3": dict(
            exp_name="Experiment 3: PretrainedResNet18 + Data Augmentation",
            model_type="resnet18",
            augment=True,
            epochs=args.epochs_resnet,
            batch_size=args.batch_size,
            lr=5e-4,
            checkpoint_path=Path("checkpoints/resnet18_aug_best.pth"),
            history_path=Path("results/resnet18_aug_history.json"),
        ),
    }

    keys = ["1", "2", "3"] if args.exp == "all" else [args.exp]
    for k in keys:
        train_experiment(**experiments[k])


if __name__ == "__main__":
    main()
