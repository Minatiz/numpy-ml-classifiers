"""Multi-Layer Perceptron (MLP) Classifier for binary seal image classification.

Implements a single hidden-layer neural network from scratch using NumPy.
The network architecture is:

    Input (128) -> Hidden (tanh) -> Output (sigmoid) -> Binary prediction

Training uses mini-batch gradient descent with full-batch updates on the
entire training set per iteration.

Architecture
------------
- **Input layer**:  128 neurons (one per feature)
- **Hidden layer**: Configurable (default 65 neurons), tanh activation
- **Output layer**: 1 neuron, sigmoid activation

Usage
-----
    python -m src.mlp_classifier --train data/seals_train.csv --test data/seals_test.csv

Author: Alex Minati
"""

import argparse
import os
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Type aliases
Parameters = Dict[str, np.ndarray | float]
Cache = Dict[str, np.ndarray]
Gradients = Dict[str, np.ndarray | float]


def load_data(
    filepath: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a space-delimited CSV and return (features, labels).

    Features are returned transposed to shape (n_features, n_samples) and
    labels are reshaped to (1, n_samples) to match the network's matrix
    multiplication conventions.

    Parameters
    ----------
    filepath : str
        Path to the space-delimited CSV file (no header).

    Returns
    -------
    x : np.ndarray, shape (n_features, n_samples)
        Transposed feature matrix.
    y : np.ndarray, shape (1, n_samples)
        Row-vector of binary labels (0 or 1).
    """
    data = pd.read_csv(filepath, delimiter=" ", header=None)
    x = data.iloc[:, 1:].values.T
    y = data.iloc[:, 0].values.reshape(1, -1)
    return x, y


# Activation functions
def hyperbolic_tangent(x: np.ndarray) -> np.ndarray:
    """Compute element-wise hyperbolic tangent.

    Parameters
    ----------
    x : np.ndarray
        Input array.

    Returns
    -------
    np.ndarray
        tanh of each element, values in (-1, 1).
    """
    return (1.0 - np.exp(-2.0 * x)) / (1.0 + np.exp(-2.0 * x))


def hyperbolic_tangent_derivative(x: np.ndarray) -> np.ndarray:
    """Derivative of tanh: 1 - tanh²(x).

    Parameters
    ----------
    x : np.ndarray
        Input array (already passed through tanh).

    Returns
    -------
    np.ndarray
        Element-wise derivative.
    """
    return 1.0 - np.power(hyperbolic_tangent(x), 2)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute element-wise sigmoid (logistic) function.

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


# Network helpers
def get_layer_sizes(
    x: np.ndarray,
    y: np.ndarray,
    hidden_units: int,
) -> Tuple[int, int, int]:
    """Determine input, hidden, and output layer sizes.

    Parameters
    ----------
    x : np.ndarray, shape (n_features, n_samples)
    y : np.ndarray, shape (1, n_samples)
    hidden_units : int
        Number of neurons in the hidden layer.

    Returns
    -------
    tuple of (input_size, hidden_size, output_size)
    """
    return x.shape[0], hidden_units, y.shape[0]


def initialize_parameters(
    input_size: int,
    hidden_size: int,
    output_size: int,
    seed: int = 0,
) -> Parameters:
    """Initialize network weights and biases.

    Weights are drawn from a small normal distribution (scale 0.01) and
    biases are initialized to zero.

    Parameters
    ----------
    input_size : int
    hidden_size : int
    output_size : int
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    params : dict
        Keys: 'weight1', 'bias1', 'weight2', 'bias2'.
    """
    np.random.seed(seed)
    scale = 0.01
    return {
        "weight1": np.random.randn(hidden_size, input_size) * scale,
        "bias1": 0.0,
        "weight2": np.random.randn(output_size, hidden_size) * scale,
        "bias2": 0.0,
    }

# Forward / backward passes
def forward_propagation(
    x: np.ndarray,
    params: Parameters,
) -> Tuple[np.ndarray, Cache]:
    """Perform a single forward pass through the network.

    Parameters
    ----------
    x : np.ndarray, shape (n_features, n_samples)
        Input features.
    params : dict
        Network parameters ('weight1', 'bias1', 'weight2', 'bias2').

    Returns
    -------
    output : np.ndarray, shape (1, n_samples)
        Sigmoid activations of the output layer.
    cache : dict
        Intermediate values needed for back-propagation.
    """
    z1 = np.dot(params["weight1"], x) + params["bias1"]
    a1 = hyperbolic_tangent(z1)
    z2 = np.dot(params["weight2"], a1) + params["bias2"]
    a2 = sigmoid(z2)

    cache = {"z1": z1, "tanh": a1, "z2": z2, "sigmoid": a2}
    return a2, cache


def backward_propagation(
    x: np.ndarray,
    y: np.ndarray,
    params: Parameters,
    cache: Cache,
) -> Gradients:
    """Compute gradients via back-propagation.

    Parameters
    ----------
    x : np.ndarray, shape (n_features, n_samples)
    y : np.ndarray, shape (1, n_samples)
    params : dict
        Current network parameters.
    cache : dict
        Cached forward-pass values.

    Returns
    -------
    gradients : dict
        Keys: 'dw1', 'db1', 'dw2', 'db2'.
    """
    n_samples = x.shape[1]

    a1 = cache["tanh"]
    a2 = cache["sigmoid"]

    dz2 = a2 - y
    dw2 = (1.0 / n_samples) * np.dot(dz2, a1.T)
    db2 = (1.0 / n_samples) * np.sum(dz2)

    dz1 = np.multiply(
        np.dot(params["weight2"].T, dz2),
        hyperbolic_tangent_derivative(a1),
    )
    dw1 = (1.0 / n_samples) * np.dot(dz1, x.T)
    db1 = (1.0 / n_samples) * np.sum(dz1)

    return {"dw1": dw1, "db1": db1, "dw2": dw2, "db2": db2}


def update_parameters(
    params: Parameters,
    gradients: Gradients,
    learning_rate: float,
) -> Parameters:
    """Apply one step of gradient descent.

    Parameters
    ----------
    params : dict
        Current network parameters.
    gradients : dict
        Computed gradients.
    learning_rate : float
        Step size.

    Returns
    -------
    params : dict
        Updated network parameters.
    """
    params["weight1"] = params["weight1"] - learning_rate * gradients["dw1"]
    params["bias1"] = params["bias1"] - learning_rate * gradients["db1"]
    params["weight2"] = params["weight2"] - learning_rate * gradients["dw2"]
    params["bias2"] = params["bias2"] - learning_rate * gradients["db2"]
    return params


# Training loop
def train_network(
    x_train: np.ndarray,
    y_train: np.ndarray,
    hidden_units: int = 65,
    learning_rate: float = 0.01,
    epochs: int = 1000,
    seed: int = 0,
) -> Parameters:
    """Train the MLP from scratch.

    Parameters
    ----------
    x_train : np.ndarray, shape (n_features, n_samples)
    y_train : np.ndarray, shape (1, n_samples)
    hidden_units : int
        Number of neurons in the hidden layer.
    learning_rate : float
        Gradient descent step size.
    epochs : int
        Number of full passes over the training data.
    seed : int
        Random seed for weight initialization.

    Returns
    -------
    params : dict
        Trained network parameters.
    """
    np.random.seed(seed)
    input_size, hidden_size, output_size = get_layer_sizes(
        x_train, y_train, hidden_units,
    )
    params = initialize_parameters(input_size, hidden_size, output_size, seed)

    for epoch in range(epochs):
        _, cache = forward_propagation(x_train, params)
        gradients = backward_propagation(x_train, y_train, params, cache)
        params = update_parameters(params, gradients, learning_rate)

    return params


# Prediction & evaluation
def predict(x: np.ndarray, params: Parameters) -> np.ndarray:
    """Generate binary predictions from the trained network.

    Parameters
    ----------
    x : np.ndarray, shape (n_features, n_samples)
    params : dict
        Trained network parameters.

    Returns
    -------
    predictions : np.ndarray, shape (1, n_samples)
        Binary predictions (0 or 1).
    """
    probabilities, _ = forward_propagation(x, params)
    predictions = (probabilities > 0.5).astype(float)
    return predictions


def confusion_matrix(
    predictions: np.ndarray,
    actuals: np.ndarray,
) -> Tuple[int, int, int, int]:
    """Compute the binary confusion matrix.

    Parameters
    ----------
    predictions : np.ndarray
        Predicted labels (0 or 1).
    actuals : np.ndarray
        Ground-truth labels (0 or 1).

    Returns
    -------
    tp, tn, fp, fn : int
    """
    tp = int(np.sum(np.logical_and(predictions == 1, actuals == 1)))
    tn = int(np.sum(np.logical_and(predictions == 0, actuals == 0)))
    fp = int(np.sum(np.logical_and(predictions == 1, actuals == 0)))
    fn = int(np.sum(np.logical_and(predictions == 0, actuals == 1)))
    return tp, tn, fp, fn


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
        If provided, saves the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    matrix_df = pd.DataFrame(
        [[tp, fp], [fn, tn]],
        index=["Positive", "Negative"],
        columns=["Positive", "Negative"],
    )
    sns.heatmap(matrix_df, annot=True, fmt="g", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix — MLP Classifier")
    ax.set_ylabel("Predicted")
    ax.set_xlabel("Actual")
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"Confusion matrix saved to {output_path}")
    plt.show()


def plot_data_distribution(
    x_train: np.ndarray,
    y_train: np.ndarray,
    output_path: str | None = None,
) -> None:
    """Scatter plot of the first two features, colored by class label.

    Parameters
    ----------
    x_train : np.ndarray, shape (n_features, n_samples)
    y_train : np.ndarray, shape (1, n_samples)
    output_path : str or None
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    pos = (y_train.flatten() == 1)
    neg = (y_train.flatten() == 0)
    ax.scatter(x_train[0, pos], x_train[1, pos], s=10, color="red", label="Class 1")
    ax.scatter(x_train[0, neg], x_train[1, neg], s=10, color="blue", label="Class 0")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Training Data Distribution (first two features)")
    ax.legend()
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150)
        print(f"Data distribution plot saved to {output_path}")
    plt.show()


# CLI entry point
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="MLP Classifier for seal image features.",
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
        "--hidden-units",
        type=int,
        default=65,
        help="Number of neurons in the hidden layer (default: 65).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Learning rate (default: 0.01).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1000,
        help="Number of training epochs (default: 1000).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save output plots (default: results/).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full MLP training and evaluation pipeline."""
    args = parse_args()

    # Data loading
    print(f"Loading training data from {args.train} ...")
    x_train, y_train = load_data(args.train)
    print(f"  -> {x_train.shape[1]} samples, {x_train.shape[0]} features")

    print(f"Loading test data from {args.test} ...")
    x_test, y_test = load_data(args.test)
    print(f"  -> {x_test.shape[1]} samples, {x_test.shape[0]} features")

    # Data visualization
    os.makedirs(args.output_dir, exist_ok=True)
    plot_data_distribution(
        x_train, y_train,
        output_path=os.path.join(args.output_dir, "data_distribution.png"),
    )

    # Training
    print(f"\nTraining MLP ({args.hidden_units} hidden units, "
          f"LR={args.lr}, {args.epochs} epochs) ...")
    params = train_network(
        x_train, y_train,
        hidden_units=args.hidden_units,
        learning_rate=args.lr,
        epochs=args.epochs,
    )

    # Evaluation
    train_preds = predict(x_train, params)
    train_acc = float(np.mean(train_preds == y_train))
    print(f"\nTrain accuracy: {train_acc:.4f}")

    test_preds = predict(x_test, params)
    test_acc = float(np.mean(test_preds == y_test))
    print(f"Test accuracy:  {test_acc:.4f}")

    tp, tn, fp, fn = confusion_matrix(test_preds, y_test)
    print(f"\nConfusion Matrix (test set):")
    print(f"  True Positives:  {tp}")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")

    # Plot
    plot_confusion_matrix(
        tp, tn, fp, fn,
        output_path=os.path.join(args.output_dir, "mlp_confusion_matrix.png"),
    )


if __name__ == "__main__":
    main()
