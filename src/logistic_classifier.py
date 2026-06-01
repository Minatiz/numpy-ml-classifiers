"""Logistic Discrimination Classifier for binary seal image classification.

Implements a logistic discrimination classifier from scratch using gradient
ascent on the log-likelihood of the sigmoid function. The classifier learns
a linear decision boundary in the 128-dimensional feature space.

Algorithm
---------
1. Initialize weight vector w to zeros.
2. For each iteration k:
   a. Compute sigmoid(y_i * dot(x_i, w)) for all training samples.
   b. Compute the gradient of the log-likelihood.
   c. Update w using a decaying learning rate: lr / (1e3 * sqrt(k + 1)).
3. Predict class labels using the learned weights with a 0.5 threshold.

Usage
-----
    python -m src.logistic_classifier --train data/seals_train.csv --test data/seals_test.csv

Author: Alex Minati
"""

import argparse
import os
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_data(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load a space-delimited CSV file and split into features and labels.

    The first column is treated as the label (0 or 1); all remaining
    columns are features.  Labels of 0 are remapped to -1 so the
    logistic discrimination formulation avoids division by zero.

    Parameters
    ----------
    filepath : str
        Path to the space-delimited CSV file (no header row).

    Returns
    -------
    x : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Label vector with values in {-1, 1}.
    """
    data = pd.read_csv(filepath, delimiter=" ", header=None)
    x = data.iloc[:, 1:].values
    y = data.iloc[:, 0].values
    y = np.where(y == 0, -1, y)
    return x, y


# Core classifier
def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the element-wise sigmoid (logistic) function.

    Parameters
    ----------
    x : np.ndarray
        Input array.

    Returns
    -------
    np.ndarray
        Sigmoid of each element, values in (0, 1).
    """
    return 1.0 / (1.0 + np.exp(-x))


def compute_log_likelihood(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
) -> Tuple[float, List[float]]:
    """Compute log-likelihood and per-sample sigmoid values.

    Parameters
    ----------
    x : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Label vector with values in {-1, 1}.
    w : np.ndarray, shape (n_features,)
        Current weight vector.

    Returns
    -------
    log_likelihood : float
        Sum of log-sigmoid values across all samples.
    sample_sigmoids : list of float
        Per-sample sigmoid(y_i * dot(x_i, w)).
    """
    log_likelihood = 0.0
    sample_sigmoids: List[float] = []
    for i in range(x.shape[0]):
        sig_val = sigmoid(y[i] * np.dot(x[i], w))
        sample_sigmoids.append(sig_val)
        log_likelihood += np.log(sig_val)
    return log_likelihood, sample_sigmoids


def compute_gradient(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    sample_sigmoids: List[float],
) -> np.ndarray:
    """Compute the gradient of the log-likelihood w.r.t. weights.

    Parameters
    ----------
    x : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Label vector.
    w : np.ndarray, shape (n_features,)
        Current weight vector (unused but kept for API consistency).
    sample_sigmoids : list of float
        Pre-computed sigmoid values for each sample.

    Returns
    -------
    grad : np.ndarray, shape (n_features,)
        Gradient vector.
    """
    grad = np.zeros(len(w))
    for i in range(x.shape[0]):
        grad += y[i] * (1.0 - sample_sigmoids[i]) * x[i]
    return grad


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_iterations: int = 1207,
    base_lr: float = 0.1,
) -> np.ndarray:
    """Train the logistic discrimination classifier via gradient ascent.

    Uses a decaying learning rate schedule:  lr_k = base_lr / (1e3 * sqrt(k+1)).

    Parameters
    ----------
    x_train : np.ndarray, shape (n_samples, n_features)
        Training feature matrix.
    y_train : np.ndarray, shape (n_samples,)
        Training labels in {-1, 1}.
    n_iterations : int, optional
        Number of gradient ascent steps (default: 1207).
    base_lr : float, optional
        Base learning rate before decay (default: 0.1).

    Returns
    -------
    w : np.ndarray, shape (n_features,)
        Learned weight vector.
    """
    w = np.zeros(x_train.shape[1])
    for k in range(1, n_iterations + 1):
        lr = base_lr / (1e3 * np.sqrt(k + 1))
        _, sample_sigmoids = compute_log_likelihood(x_train, y_train, w)
        grad = compute_gradient(x_train, y_train, w, sample_sigmoids)
        w = w + lr * grad
    return w


def predict(x: np.ndarray, w: np.ndarray) -> List[int]:
    """Predict class labels using the learned weight vector.

    Applies sigmoid(dot(x_i, w)) and thresholds at 0.5.

    Parameters
    ----------
    x : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    w : np.ndarray, shape (n_features,)
        Learned weight vector.

    Returns
    -------
    predictions : list of int
        Predicted labels, each in {-1, 1}.
    """
    predictions: List[int] = []
    for i in range(len(x)):
        prob = sigmoid(np.dot(x[i], w))
        predictions.append(1 if prob >= 0.5 else -1)
    return predictions


# Evaluation
def confusion_matrix(
    predictions: List[int],
    actuals: np.ndarray,
) -> Tuple[int, int, int, int]:
    """Compute the binary confusion matrix.

    Parameters
    ----------
    predictions : list of int
        Predicted labels in {-1, 1}.
    actuals : np.ndarray
        Ground-truth labels in {-1, 1}.

    Returns
    -------
    tp : int  True positives  (predicted 1, actual 1).
    tn : int  True negatives  (predicted -1, actual -1).
    fp : int  False positives (predicted 1, actual -1).
    fn : int  False negatives (predicted -1, actual 1).
    """
    tp = tn = fp = fn = 0
    for pred, actual in zip(predictions, actuals):
        if pred == actual:
            if pred == 1:
                tp += 1
            else:
                tn += 1
        else:
            if pred == 1:
                fp += 1
            else:
                fn += 1
    return tp, tn, fp, fn


def accuracy(predictions: List[int], actuals: np.ndarray) -> float:
    """Compute classification accuracy.

    Parameters
    ----------
    predictions : list of int
        Predicted labels.
    actuals : np.ndarray
        Ground-truth labels.

    Returns
    -------
    float
        Accuracy in [0, 1].
    """
    tp, tn, fp, fn = confusion_matrix(predictions, actuals)
    return float(tp + tn) / float(tp + tn + fp + fn)


def plot_confusion_matrix(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
    output_path: str | None = None,
) -> None:
    """Display (and optionally save) a heatmap of the confusion matrix.

    Parameters
    ----------
    tp, tn, fp, fn : int
        Confusion matrix counts.
    output_path : str or None
        If provided, the figure is saved to this path.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    matrix_df = pd.DataFrame(
        [[tp, fp], [fn, tn]],
        index=["Positive", "Negative"],
        columns=["Positive", "Negative"],
    )
    sns.heatmap(matrix_df, annot=True, fmt="g", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix — Logistic Discrimination")
    ax.set_ylabel("Predicted")
    ax.set_xlabel("Actual")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"Confusion matrix saved to {output_path}")
    plt.show()


# CLI entry point
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Logistic Discrimination Classifier for seal image features.",
    )
    parser.add_argument(
        "--train",
        type=str,
        default=os.path.join("data", "seals_train.csv"),
        help="Path to training CSV (space-delimited, label in first column).",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=os.path.join("data", "seals_test.csv"),
        help="Path to test CSV (space-delimited, label in first column).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1207,
        help="Number of gradient ascent iterations (default: 1207).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.1,
        help="Base learning rate (default: 0.1).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save output plots (default: results/).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full training and evaluation pipeline."""
    args = parse_args()

    # Data loading
    print(f"Loading training data from {args.train} ...")
    x_train, y_train = load_data(args.train)
    print(f"  -> {x_train.shape[0]} samples, {x_train.shape[1]} features")

    print(f"Loading test data from {args.test} ...")
    x_test, y_test = load_data(args.test)
    print(f"  -> {x_test.shape[0]} samples, {x_test.shape[1]} features")

    # Training
    print(f"\nTraining logistic discrimination classifier "
          f"({args.iterations} iterations, base LR={args.lr}) ...")
    w = fit(x_train, y_train, n_iterations=args.iterations, base_lr=args.lr)

    # Evaluation
    train_preds = predict(x_train, w)
    test_preds = predict(x_test, w)

    train_acc = accuracy(train_preds, y_train)
    test_acc = accuracy(test_preds, y_test)
    print(f"\nTrain accuracy: {train_acc:.4f}")
    print(f"Test accuracy:  {test_acc:.4f}")

    tp, tn, fp, fn = confusion_matrix(test_preds, y_test)
    print(f"\nConfusion Matrix (test set):")
    print(f"  True Positives:  {tp}")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")

    # Plot
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "logistic_confusion_matrix.png")
    plot_confusion_matrix(tp, tn, fp, fn, output_path=output_path)


if __name__ == "__main__":
    main()
