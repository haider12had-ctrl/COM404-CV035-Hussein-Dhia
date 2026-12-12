# Retinal OCT Disease Classification (CV-035)

**Student:** Hussein Dhia Ali Khalloof Al-Taie (Morning Study)  
**Course:** COM404 - Computer Vision, Al-Farabi University  

## Problem Description
This project classifies retinal Optical Coherence Tomography (OCT) scans into four diagnostic categories: `CNV` (Choroidal Neovascularization), `DME` (Diabetic Macular Edema), `Drusen`, and `Normal`.  
The goal is to train and evaluate deep learning computer vision models that accurately distinguish retinal pathologies from grayscale cross-sectional OCT imagery.  
Model performance is evaluated using overall Classification **Accuracy** and **macro-AUC** across all four classes.

## Dataset
- **Dataset:** `OCTMNIST` from [MedMNIST v2](https://medmnist.com/)
- **Splits:** Official `train`, `val`, and `test` splits provided by `medmnist`
- **Classes (4):** `0: CNV`, `1: DME`, `2: Drusen`, `3: Normal`

## Day 1 Setup & Usage
```bash
pip install -r requirements.txt
python src/prepare_data.py
```

## AI Assistance Acknowledgment
AI tools (**Gemini / Antigravity**) were used for coding assistance, project setup, and environment configuration. All code, configurations, and outputs have been reviewed and understood by the student.
