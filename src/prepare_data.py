import os
import numpy as np
import matplotlib.pyplot as plt
from medmnist import OCTMNIST, INFO

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    info = INFO["octmnist"]
    label_names = info["label"]
    print("Classes:", label_names)

    splits = ["train", "val", "test"]
    datasets = {}
    for split in splits:
        ds = OCTMNIST(split=split, download=True, root="data")
        datasets[split] = ds
        labels = ds.labels.flatten()
        counts = {label_names[str(k)]: int(np.sum(labels == k)) for k in range(4)}
        print(f"{split.upper()} ({len(ds)} images): {counts}")

    # Save a grid of 50 samples for initial inspection (Day 1 requirement)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(datasets["train"]), size=50, replace=False)

    fig, axes = plt.subplots(5, 10, figsize=(15, 8))
    for ax, idx in zip(axes.flat, indices):
        img, lbl = datasets["train"][idx]
        ax.imshow(img, cmap="gray")
        short_name = ["CNV", "DME", "Drusen", "Normal"][int(lbl[0])]
        ax.set_title(short_name, fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/day1_50_samples.png", dpi=150)
    print("Saved 50-sample inspection grid to results/day1_50_samples.png")

if __name__ == "__main__":
    main()
