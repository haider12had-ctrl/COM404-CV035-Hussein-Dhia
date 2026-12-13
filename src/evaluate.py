import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from medmnist import OCTMNIST
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import CLASS_NAMES, BaselineCNN, PretrainedResNet18, count_trainable_params


EXPERIMENTS = [
    {
        "id": "baseline_cnn",
        "label": "BaselineCNN (Scratch, No Aug)",
        "short_label": "BaselineCNN (Scratch)",
        "model_type": "baseline_cnn",
        "augment": False,
        "checkpoint": Path("checkpoints/baseline_cnn_best.pth"),
        "history": Path("results/baseline_cnn_history.json"),
    },
    {
        "id": "resnet18_no_aug",
        "label": "PretrainedResNet18 (No Aug)",
        "short_label": "ResNet18 (No Aug)",
        "model_type": "resnet18",
        "augment": False,
        "checkpoint": Path("checkpoints/resnet18_no_aug_best.pth"),
        "history": Path("results/resnet18_no_aug_history.json"),
    },
    {
        "id": "resnet18_aug",
        "label": "PretrainedResNet18 + Augmentation",
        "short_label": "ResNet18 + Aug",
        "model_type": "resnet18",
        "augment": True,
        "checkpoint": Path("checkpoints/resnet18_aug_best.pth"),
        "history": Path("results/resnet18_aug_history.json"),
    },
]


def load_test_loader(data_dir: str = "data", batch_size: int = 256):
    ds = OCTMNIST(split="test", download=True, root=data_dir)
    raw_imgs = ds.imgs  # (1000, 28, 28) uint8
    images = torch.from_numpy(raw_imgs).unsqueeze(1).float().div_(255.0)
    images = (images - 0.5) / 0.5
    labels = torch.from_numpy(ds.labels.flatten()).long()
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, raw_imgs, labels.numpy()


def build_model(model_type: str, device: torch.device):
    if model_type == "baseline_cnn":
        return BaselineCNN(num_classes=len(CLASS_NAMES)).to(device)
    if model_type == "resnet18":
        return PretrainedResNet18(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    raise ValueError(f"Unknown model_type: {model_type}")


@torch.no_grad()
def predict_probs(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs_list = []
    for images, _ in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        probs_list.append(probs.cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def plot_training_curves(histories: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {
        "baseline_cnn": "#d97706",
        "resnet18_no_aug": "#2563eb",
        "resnet18_aug": "#059669",
    }

    for exp in EXPERIMENTS:
        eid = exp["id"]
        if eid not in histories:
            continue
        h = histories[eid]
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        c = colors[eid]

        axes[0].plot(epochs, h["train_loss"], linestyle="--", color=c, alpha=0.65, label=f"{exp['short_label']} Train")
        axes[0].plot(epochs, h["val_loss"], marker="o", markersize=4, color=c, linewidth=2, label=f"{exp['short_label']} Val")

        axes[1].plot(epochs, h["train_acc"], linestyle="--", color=c, alpha=0.65, label=f"{exp['short_label']} Train")
        axes[1].plot(epochs, h["val_acc"], marker="o", markersize=4, color=c, linewidth=2, label=f"{exp['short_label']} Val")

    axes[0].set_title("Training & Validation Loss (Scratch vs Pretrained)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Training & Validation Accuracy (Scratch vs Pretrained)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, best_label: str, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    acc = accuracy_score(y_true, y_pred)
    ax.set_title(f"Test Confusion Matrix (n={len(y_true)})\n{best_label} | Acc = {acc:.4f}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_failure_cases(
    raw_imgs: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    best_label: str,
    out_path: Path,
    num_cases: int = 3,
):
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        print("No misclassified samples found on test set.")
        return

    # Select high-confidence misclassifications to highlight informative failure modes
    wrong_conf = y_probs[wrong_indices, y_pred[wrong_indices]]
    order = np.argsort(-wrong_conf)
    chosen = wrong_indices[order[:num_cases]]

    fig, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 4.2))
    if len(chosen) == 1:
        axes = [axes]

    for ax, idx in zip(axes, chosen):
        t_cls = CLASS_NAMES[int(y_true[idx])]
        p_cls = CLASS_NAMES[int(y_pred[idx])]
        p_prob = y_probs[idx, int(y_pred[idx])] * 100.0
        t_prob = y_probs[idx, int(y_true[idx])] * 100.0
        ax.imshow(raw_imgs[idx], cmap="gray")
        ax.set_title(
            f"Test #{idx}\nTrue: {t_cls} ({t_prob:.1f}%)\nPred: {p_cls} ({p_prob:.1f}%)",
            fontsize=9.5,
            color="#991b1b",
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(f"Misclassified Test Failure Examples — {best_label}", fontsize=11, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(all_results: list, probs_map: dict, y_true: np.ndarray, best_id: str, out_path: Path):
    y_bin = label_binarize(y_true, classes=list(range(len(CLASS_NAMES))))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))

    # Left panel: Best model per-class ROC + Macro-average ROC
    best_probs = probs_map[best_id]
    best_name = next(r["experiment"] for r in all_results if r["id"] == best_id)
    class_colors = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6"]

    fpr_dict, tpr_dict = {}, {}
    for i, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], best_probs[:, i])
        roc_auc = auc(fpr, tpr)
        fpr_dict[i], tpr_dict[i] = fpr, tpr
        axes[0].plot(fpr, tpr, color=class_colors[i], lw=2, label=f"{cname} (AUC = {roc_auc:.4f})")

    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(len(CLASS_NAMES))]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(len(CLASS_NAMES)):
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
    mean_tpr /= len(CLASS_NAMES)
    best_row = next(r for r in all_results if r["id"] == best_id)
    macro_auc = best_row["test_macro_auc"]

    axes[0].plot(all_fpr, mean_tpr, color="#111827", linestyle=":", lw=2.5, label=f"Macro-Avg (AUC = {macro_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[0].set_title(f"Per-Class ROC Curves ({best_name})", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right panel: Macro-average ROC comparison across all 3 experiments
    model_colors = {
        "baseline_cnn": "#d97706",
        "resnet18_no_aug": "#2563eb",
        "resnet18_aug": "#059669",
    }
    for res in all_results:
        eid = res["id"]
        probs = probs_map[eid]
        fprs, tprs = [], []
        for i in range(len(CLASS_NAMES)):
            f_i, t_i, _ = roc_curve(y_bin[:, i], probs[:, i])
            fprs.append(f_i)
            tprs.append(t_i)
        grid_fpr = np.unique(np.concatenate(fprs))
        m_tpr = np.zeros_like(grid_fpr)
        for f_i, t_i in zip(fprs, tprs):
            m_tpr += np.interp(grid_fpr, f_i, t_i)
        m_tpr /= len(CLASS_NAMES)
        axes[1].plot(
            grid_fpr,
            m_tpr,
            color=model_colors[eid],
            lw=2.2,
            label=f"{res['short_label']} (Macro-AUC = {res['test_macro_auc']:.4f})",
        )

    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[1].set_title("Macro-Average ROC Comparison (All 3 Experiments)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    os.chdir(ROOT_DIR)
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader, raw_imgs, y_true = load_test_loader(data_dir="data")
    print(f"Loaded official OCTMNIST test set: {len(y_true)} images | Device: {device}")

    all_results = []
    probs_map = {}
    preds_map = {}
    histories = {}

    for exp in EXPERIMENTS:
        ckpt_path = exp["checkpoint"]
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}. Run src/train.py first.")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(exp["model_type"], device)
        model.load_state_dict(ckpt["state_dict"])
        trainable_params = count_trainable_params(model)

        probs = predict_probs(model, test_loader, device)
        preds = probs.argmax(axis=1)

        test_acc = float(accuracy_score(y_true, preds))
        macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        macro_f1 = float(f1_score(y_true, preds, average="macro"))
        per_class_auc_vals = roc_auc_score(y_true, probs, multi_class="ovr", average=None)
        per_class_auc = {cname: round(float(val), 5) for cname, val in zip(CLASS_NAMES, per_class_auc_vals)}

        report = classification_report(y_true, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0)

        if exp["history"].exists():
            with open(exp["history"], "r", encoding="utf-8") as f:
                histories[exp["id"]] = json.load(f)

        row = {
            "id": exp["id"],
            "experiment": exp["label"],
            "short_label": exp["short_label"],
            "model_type": exp["model_type"],
            "data_augmentation": exp["augment"],
            "trainable_params": trainable_params,
            "best_epoch": int(ckpt.get("epoch", 0)),
            "val_acc": round(float(ckpt.get("val_acc", 0.0)), 5),
            "val_macro_auc": round(float(ckpt.get("val_macro_auc", 0.0)), 5),
            "test_accuracy": round(test_acc, 5),
            "test_macro_auc": round(macro_auc, 5),
            "test_macro_f1": round(macro_f1, 5),
            "per_class_auc": per_class_auc,
            "classification_report": report,
        }
        all_results.append(row)
        probs_map[exp["id"]] = probs
        preds_map[exp["id"]] = preds

        print(
            f"  {exp['label']:<36} | Test Acc: {test_acc:.4f} | Macro-AUC: {macro_auc:.4f} | Macro-F1: {macro_f1:.4f}"
        )

    best_row = max(all_results, key=lambda r: (r["test_macro_auc"], r["test_accuracy"]))
    best_id = best_row["id"]
    print(f"\nBest model on test set: {best_row['experiment']} (Acc={best_row['test_accuracy']:.4f}, Macro-AUC={best_row['test_macro_auc']:.4f})")

    summary_payload = {
        "dataset": "OCTMNIST (MedMNIST v2)",
        "test_samples": int(len(y_true)),
        "classes": CLASS_NAMES,
        "best_model_id": best_id,
        "best_model_name": best_row["experiment"],
        "experiments": all_results,
    }
    with open("results/metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    csv_fields = [
        "experiment",
        "model_type",
        "data_augmentation",
        "trainable_params",
        "best_epoch",
        "val_acc",
        "val_macro_auc",
        "test_accuracy",
        "test_macro_auc",
        "test_macro_f1",
        "auc_CNV",
        "auc_DME",
        "auc_Drusen",
        "auc_Normal",
    ]
    with open("results/metrics_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in all_results:
            writer.writerow(
                {
                    "experiment": r["experiment"],
                    "model_type": r["model_type"],
                    "data_augmentation": r["data_augmentation"],
                    "trainable_params": r["trainable_params"],
                    "best_epoch": r["best_epoch"],
                    "val_acc": r["val_acc"],
                    "val_macro_auc": r["val_macro_auc"],
                    "test_accuracy": r["test_accuracy"],
                    "test_macro_auc": r["test_macro_auc"],
                    "test_macro_f1": r["test_macro_f1"],
                    "auc_CNV": r["per_class_auc"]["CNV"],
                    "auc_DME": r["per_class_auc"]["DME"],
                    "auc_Drusen": r["per_class_auc"]["Drusen"],
                    "auc_Normal": r["per_class_auc"]["Normal"],
                }
            )

    plot_training_curves(histories, Path("results/training_curves.png"))
    plot_confusion_matrix(y_true, preds_map[best_id], best_row["experiment"], Path("results/confusion_matrix.png"))
    plot_failure_cases(raw_imgs, y_true, preds_map[best_id], probs_map[best_id], best_row["experiment"], Path("results/failure_cases.png"), num_cases=3)
    plot_roc_curves(all_results, probs_map, y_true, best_id, Path("results/roc_curves.png"))

    print("Saved results/metrics_summary.json, results/metrics_table.csv, and all figures to results/.")


if __name__ == "__main__":
    main()
