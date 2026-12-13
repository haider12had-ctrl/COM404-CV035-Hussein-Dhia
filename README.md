# Retinal OCT Disease Classification (CV-035)

- **Student:** Hussein Dhia Ali Khalloof Al-Taie (Morning Study)
- **Course:** COM404 - Computer Vision, Al-Farabi University
- **Project Code:** CV-035
- **Report:** [Two-Page Final Report (PDF)](report/report.pdf)

## Problem
Retinal Optical Coherence Tomography (OCT) scans are used by ophthalmologists to diagnose sight-threatening macular diseases. This project builds and compares automated deep-learning classifiers to categorize retinal OCT images into four clinical classes: **CNV** (choroidal neovascularization), **DME** (diabetic macular edema), **Drusen**, and **Normal**, evaluated by classification accuracy and threshold-free OVR macro-AUC.

## Dataset
- **Name:** OCTMNIST (MedMNIST v2, 1-channel `28x28` grayscale)
- **Source:** https://medmnist.com/
- **Official Splits:**
  - `train`: 97,477 images (`CNV`: 33,484, `DME`: 10,213, `Drusen`: 7,754, `Normal`: 46,026)
  - `val`: 10,832 images (`CNV`: 3,721, `DME`: 1,135, `Drusen`: 862, `Normal`: 5,114)
  - `test`: 1,000 images (balanced: 250 per class)

![50 OCTMNIST Training Samples](results/day1_50_samples.png)

## Repository Structure
```text
COM404-CV035-Hussein-Dhia/
├── checkpoints/                 # Ignored by git (*.pth weights)
├── data/                        # OCTMNIST dataset cache (ignored by git)
├── report/                      # Two-page academic PDF report
│   └── report.pdf
├── results/                     # Saved metrics (JSON/CSV) and figures (PNG)
├── src/
│   ├── prepare_data.py          # Downloads OCTMNIST and saves 50-sample grid
│   ├── model.py                 # BaselineCNN (scratch) & PretrainedResNet18
│   ├── train.py                 # Seeded training pipeline for all 3 experiments
│   ├── evaluate.py              # Test evaluation, CSV/JSON summary, and plots
│   └── generate_report.py       # Builds the 2-page A4 report (report/report.pdf)
├── .gitignore
├── requirements.txt
└── README.md
```

## Exact Reproduction Commands (Fresh Clone)
```bash
git clone https://github.com/haider12had-ctrl/COM404-CV035-Hussein-Dhia.git
cd COM404-CV035-Hussein-Dhia
pip install -r requirements.txt
python src/prepare_data.py
python src/model.py
python src/train.py
python src/evaluate.py
python src/generate_report.py
```

The final 2-page summary PDF is available directly at [report/report.pdf](report/report.pdf).

### Experimental Setup
- **Reproducibility:** Fixed random seed `42` across `random`, `numpy`, `torch`, and `DataLoader` shuffling.
- **Imbalance Handling:** Square-root inverse-frequency class weights in `CrossEntropyLoss` to compensate for the `6:1` `Normal` vs. `Drusen` training skew while evaluating on the balanced test split.
- **Models:**
  1. `BaselineCNN` (from scratch): 3 convolutional blocks (`1 -> 32 -> 64 -> 128` channels, `3x3` kernels, BatchNorm, ReLU, MaxPool, Global Average Pooling, Dropout classification head), **101,412** trainable parameters, 8 epochs (`AdamW`, `lr=1e-3`, `CosineAnnealingLR`).
  2. `PretrainedResNet18`: ImageNet-pretrained `resnet18` adapted for 1-channel `28x28` OCT scans (channel repetition + 4-class dropout linear head), **11,178,564** trainable parameters, 5 epochs (`AdamW`, `max_lr=5e-4`, `OneCycleLR`).
  3. `PretrainedResNet18 + Data Augmentation`: Same architecture trained with anatomically valid OCT augmentations: random horizontal flip (`p=0.5`), small rotation (`±10°`), and random affine translation (`±6%`).

## Results Summary (Official Test Split, n = 1,000)

| Experiment | Trainable Params | Augmentation | Best Epoch | Val Acc | Val Macro-AUC | Test Accuracy | Test Macro-AUC | Test Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BaselineCNN (Scratch, No Aug)** | 101,412 | No | 8 | 0.8952 | 0.9682 | **0.7840** | **0.9574** | **0.7761** |
| **PretrainedResNet18 (No Aug)** | 11,178,564 | No | 5 | **0.9101** | **0.9742** | 0.7470 | 0.9441 | 0.7253 |
| **PretrainedResNet18 + Augmentation** | 11,178,564 | Yes | 5 | 0.8769 | 0.9609 | 0.7590 | 0.9513 | 0.7319 |

### Per-Class Test ROC-AUC

| Experiment | CNV AUC | DME AUC | Drusen AUC | Normal AUC |
| :--- | :---: | :---: | :---: | :---: |
| **BaselineCNN (Scratch, No Aug)** | 0.9735 | 0.9658 | **0.9232** | **0.9673** |
| **PretrainedResNet18 (No Aug)** | 0.9688 | 0.9512 | 0.8968 | 0.9597 |
| **PretrainedResNet18 + Augmentation** | **0.9808** | **0.9715** | 0.8970 | 0.9558 |

### Key Findings
- **Data Augmentation Improves Generalization:** Adding horizontal flip, `±10°` rotation, and `±6%` translation reduced `PretrainedResNet18` overfitting on the imbalanced training set and improved test accuracy (`0.7470 -> 0.7590`) and macro-AUC (`0.9441 -> 0.9513`).
- **Resolution-Matched Architecture Advantage:** At `28x28` resolution, the lightweight 3-block `BaselineCNN` preserves fine retinal layer texture without the aggressive `7x7` stride-2 stem and `3x3` max-pool downsampling of standard ImageNet `ResNet-18`, yielding the strongest test accuracy (`0.7840`) and macro-AUC (`0.9574`).
- **Clinical Error Analysis:** Most misclassifications occur on **Drusen** (confused with **CNV** or **Normal**), where subtle RPE elevations overlap visually with early neovascular lesions or scan-border alignment artifacts at `28x28` resolution.

## Result Figures

### Training & Validation Curves
![Training and Validation Curves](results/training_curves.png)

### Threshold-Free ROC Evaluation
![Multi-Class ROC Curves](results/roc_curves.png)

### Best Model Confusion Matrix
![Test Confusion Matrix](results/confusion_matrix.png)

### Failure Case Inspection
![Misclassified Failure Cases](results/failure_cases.png)
