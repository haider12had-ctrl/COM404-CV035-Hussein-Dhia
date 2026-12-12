"""Day 1: Download and inspect the OCTMNIST dataset from MedMNIST v2."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from medmnist import INFO, OCTMNIST

SHORT_LABELS = {
    0: "CNV",
    1: "DME",
    2: "Drusen",
    3: "Normal",
}


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    data_dir = root_dir / "data"
    results_dir = root_dir / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    info = INFO["octmnist"]
    print("Dataset:", info.get("python_class", "OCTMNIST"))
    print("Task:", info.get("task", "multi-class"))
    print("Classes:", info.get("label", {}))
    print("-" * 50)

    datasets = {}
    for split in ("train", "val", "test"):
        ds = OCTMNIST(split=split, download=True, root=str(data_dir))
        datasets[split] = ds
        labels = np.asarray(ds.labels).reshape(-1)
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        print(f"{split.upper()} split (total = {total}):")
        for cls_id, count in zip(unique, counts):
            cls_name = SHORT_LABELS.get(int(cls_id), str(cls_id))
            print(f"  Class {int(cls_id)} ({cls_name}): {int(count)}")

    train_ds = datasets["train"]
    train_imgs = np.asarray(train_ds.imgs)
    train_labels = np.asarray(train_ds.labels).reshape(-1)

    rng = np.random.default_rng(seed=42)
    sample_indices = rng.choice(len(train_imgs), size=50, replace=False)

    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for ax, idx in zip(axes.flat, sample_indices):
        img = train_imgs[idx]
        label_id = int(train_labels[idx])
        ax.imshow(img, cmap="gray")
        ax.set_title(SHORT_LABELS.get(label_id, str(label_id)), fontsize=9)
        ax.axis("off")

    fig.suptitle("OCTMNIST - 50 Random Training Samples (seed=42)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    output_path = results_dir / "day1_50_samples.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print("-" * 50)
    print(f"Saved sample grid to: {output_path}")


if __name__ == "__main__":
    main()
