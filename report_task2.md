---
title: "Task 2 — Deep Learning Project"
subtitle: "Handwritten Digit Image Classification"
author: "AI Internship — Alfido Tech"
---

# Task 2: Deep Learning — Image Project

## 1. Objective

Build a neural network that classifies 8x8 grayscale images of handwritten
digits (0–9).

## 2. Dataset

- **Source:** `sklearn.datasets.load_digits` (bundled with scikit-learn) —
  1,797 images, 8x8 pixels (64 features when flattened), 10 balanced classes.
- Chosen over MNIST because this sandbox has no internet access to download
  external datasets or install PyTorch/TensorFlow; `digits` is a real,
  bundled image dataset that needs no download.

![Sample digits](plots/sample_digits.png)

## 3. Approach

Two models were trained and compared:

1. **From-scratch neural network (NumPy)** — a fully-connected network
   (64 → 64 → 32 → 10) with ReLU activations and a softmax output layer,
   trained with mini-batch gradient descent and manually implemented
   backpropagation. This demonstrates understanding of DL fundamentals
   (forward pass, backprop, cross-entropy loss, weight updates) rather
   than relying on a framework.
2. **scikit-learn `MLPClassifier`** — a production-grade baseline with the
   same architecture, for comparison.

An equivalent **PyTorch** implementation (`digits_pytorch_equivalent.py`)
is included in this folder — architecture-identical — to be run on Colab
or any machine with internet access, since PyTorch/TensorFlow could not be
installed in this offline sandbox.

## 4. Training

- 60 epochs, batch size 32, learning rate 0.3 (from-scratch NN, plain SGD)
- Features standardized with `StandardScaler` before training
- 80/20 stratified train/test split

![Training curves](plots/training_curves.png)

Training loss drops from ~0.15 to ~0.0003 and test accuracy stabilizes
around epoch 20, indicating the network converges well without diverging
or needing early stopping.

## 5. Results

| Model | Test Accuracy |
|---|---|
| From-scratch NumPy NN | 96.9% |
| scikit-learn MLPClassifier | 96.7% |

Per-class performance (MLPClassifier) ranged from 0.92–1.00 F1-score
across all 10 digit classes, with digits **1** and **8** being the most
frequently confused (visually similar shapes at low resolution).

![Confusion Matrix](plots/confusion_matrix.png)

## 6. Interpretation

Both implementations reach ~97% accuracy, confirming the from-scratch
backpropagation implementation is mathematically correct — it matches a
mature library's result. Misclassifications cluster among visually similar
digit pairs (1/8, 3/9), which is expected at 8x8 resolution and would
likely improve with a convolutional architecture and/or the full 28x28
MNIST dataset.

## 7. Files in this submission

- `deep_learning.py` — full experiment (NumPy NN + sklearn MLP + plots)
- `deep_learning.ipynb` — same content as a runnable Jupyter notebook
- `digits_pytorch_equivalent.py` — equivalent PyTorch version for a
  networked environment
- `metrics.json` — accuracy results
- `plots/` — sample images, training curves, confusion matrix

## 8. How to run

```bash
python deep_learning.py                      # NumPy + sklearn version (no internet needed)
python digits_pytorch_equivalent.py           # PyTorch version (needs `pip install torch`)
```
