# Seal Image Binary Classifier

From-scratch implementations of a **Logistic Discrimination Classifier** and a **Multi-Layer Perceptron (MLP)** for binary classification of seal images, built entirely with NumPy, no ML frameworks.

## Overview

This project demonstrates two fundamental machine learning approaches to binary classification, implemented without scikit-learn, TensorFlow, or PyTorch. Both classifiers operate on a 128-dimensional feature vector extracted from seal images and predict a binary label.

| Model | Architecture | Activation | Optimizer |
|-------|-------------|------------|-----------|
| Logistic Discrimination | Linear (128 → 1) | Sigmoid | Gradient ascent with decaying LR |
| MLP | 128 → 65 → 1 | tanh (hidden) + sigmoid (output) | Gradient descent |

## Dataset

| Split | Samples | Features | Classes |
|-------|---------|----------|---------|
| Train | 1,207 | 128 | 2 (0, 1) |
| Test | 213 | 128 | 2 (0, 1) |

The data files are space-delimited CSVs with no header row. The first column is the binary class label; the remaining 128 columns are numeric features.

## Project Structure

```
mlp_and_logistic_classifier/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── setup.py                   # Package configuration
├── .gitignore
├── data/
│   ├── seals_train.csv        # Training set (1,207 × 129)
│   └── seals_test.csv         # Test set (213 × 129)
└── src/
    ├── __init__.py
    ├── logistic_classifier.py # Logistic discrimination classifier
    └── mlp_classifier.py      # Multi-layer perceptron classifier
```

## Installation

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Logistic Discrimination Classifier

```bash
python -m src.logistic_classifier --train data/seals_train.csv --test data/seals_test.csv
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--train` | `data/seals_train.csv` | Path to training data |
| `--test` | `data/seals_test.csv` | Path to test data |
| `--iterations` | `1207` | Number of gradient ascent steps |
| `--lr` | `0.1` | Base learning rate |
| `--output-dir` | `results/` | Directory for saved plots |

### MLP Classifier

```bash
python -m src.mlp_classifier --train data/seals_train.csv --test data/seals_test.csv
```

**Options:**

| Flag | Default | Description |
|------|---------|-------------|
| `--train` | `data/seals_train.csv` | Path to training data |
| `--test` | `data/seals_test.csv` | Path to test data |
| `--hidden-units` | `65` | Neurons in hidden layer |
| `--lr` | `0.01` | Learning rate |
| `--epochs` | `1000` | Training epochs |
| `--output-dir` | `results/` | Directory for saved plots |

## Model Details

### Logistic Discrimination Classifier

The logistic discrimination classifier learns a weight vector **w** by maximizing the log-likelihood:

```
L(w) = Σ log σ(yᵢ · xᵢᵀw)
```

where σ is the sigmoid function and yᵢ ∈ {-1, +1}. The learning rate decays as:

```
lr_k = base_lr / (10³ · √(k + 1))
```

**Prediction:** classify as +1 if σ(xᵀw) ≥ 0.5, else -1.

### MLP Classifier

A single hidden-layer feedforward network:

```
Input (128) ──→ Hidden (65, tanh) ──→ Output (1, sigmoid)
```

- **Forward pass:** z₁ = W₁x + b₁, a₁ = tanh(z₁), z₂ = W₂a₁ + b₂, ŷ = σ(z₂)
- **Backward pass:** Standard backpropagation with cross-entropy loss gradient
- **Weight initialization:** Small random normal (scale = 0.01), biases = 0

## Output

Both classifiers produce:
- **Train / test accuracy** printed to stdout
- **Confusion matrix** (heatmap) saved to `results/`

## Requirements

- Python ≥ 3.8
- NumPy ≥ 1.21
- pandas ≥ 1.3
- matplotlib ≥ 3.4
- seaborn ≥ 0.11
