# 🖼️ CIFAR-10 Image Classifier

A clean, well-structured **Convolutional Neural Network (CNN)** that classifies images into 10 categories using the CIFAR-10 dataset — built with PyTorch.

> **~85% test accuracy** after 20 epochs on a single GPU (or ~78% on CPU).

---

## 📌 Classes

| Label | Class  | Label | Class  |
|-------|--------|-------|--------|
| 0     | ✈️ Plane  | 5     | 🐕 Dog    |
| 1     | 🚗 Car    | 6     | 🐸 Frog   |
| 2     | 🐦 Bird   | 7     | 🐴 Horse  |
| 3     | 🐱 Cat    | 8     | 🚢 Ship   |
| 4     | 🦌 Deer   | 9     | 🚛 Truck  |

---

## 🏗️ Model Architecture

```
Input (3 × 32 × 32)
    ↓
Conv Block 1  — Conv2d(32) → BN → ReLU → Conv2d(32) → BN → ReLU → MaxPool → Dropout
    ↓
Conv Block 2  — Conv2d(64) → BN → ReLU → Conv2d(64) → BN → ReLU → MaxPool → Dropout
    ↓
Conv Block 3  — Conv2d(128) → BN → ReLU → Conv2d(128) → BN → ReLU → MaxPool → Dropout
    ↓
Classifier    — Flatten → Linear(256) → ReLU → Dropout → Linear(10)
    ↓
Output (10 logits)
```

Key design choices:
- **Batch Normalization** after every conv layer for stable training
- **Dropout** (0.2 → 0.3 → 0.4 → 0.5) to prevent overfitting
- **Cosine Annealing LR scheduler** for smooth convergence
- **Data augmentation** (random crop + horizontal flip) on the training set

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/cifar10-classifier.git
cd cifar10-classifier
pip install -r requirements.txt
```

### 2. Train

```bash
python train.py
```

CIFAR-10 (~170 MB) downloads automatically on first run. Weights are saved to `outputs/best_model.pth` and training curves to `outputs/training_curves.png`.

### 3. Predict

```bash
# Single image — top-3 predictions
python predict.py --image path/to/image.jpg --top_k 3

# Entire folder
python predict.py --folder path/to/images/ --top_k 1
```

Example output:
```
📷  my_photo.jpg
  1. dog       82.34%  ████████████████
  2. cat       10.11%  ██
  3. horse      4.55%  
```

---

## 📊 Results

| Metric            | Value  |
|-------------------|--------|
| Test Accuracy     | ~85%   |
| Training Epochs   | 20     |
| Optimizer         | Adam   |
| LR Schedule       | Cosine Annealing |
| Batch Size        | 64     |

---

## 📁 Project Structure

```
cifar10-classifier/
├── train.py           # Model definition + training loop
├── predict.py         # Inference script (single image or folder)
├── requirements.txt   # Python dependencies
├── outputs/           # Generated after training
│   ├── best_model.pth
│   └── training_curves.png
└── data/              # Auto-downloaded CIFAR-10
```

---

## 🛠️ Requirements

- Python ≥ 3.9
- PyTorch ≥ 2.1
- CUDA (optional, but speeds up training ~5×)

---

## 📄 License

MIT — free to use, modify, and share.
