"""Check NumPy backpropagation against PyTorch and print a gradient comparison table."""

import numpy as np
import torch
from torch.nn import functional as F

from mlp.model import MLP

DATA_SEED = 4330
MODEL_SEED = 0
BATCH_SIZE = 8
N_FEATURES = 5
HIDDEN_SIZES = (6, 4)
N_CLASSES = 3
WEIGHT_DECAYS = (0.0, 0.1)
RTOL = 1e-10
ATOL = 1e-12


def check_agreement(task, activation, weight_decay):
    """Assert forward and gradient agreement and return max errors (dW, db) by layer."""
    rng = np.random.default_rng(DATA_SEED)
    X = rng.standard_normal((BATCH_SIZE, N_FEATURES), dtype=np.float64)
    classification = task == "classification"
    n_out = N_CLASSES if classification else 1
    model = MLP(
        hidden_sizes=HIDDEN_SIZES, activation=activation, task=task, init="he",
        weight_decay=weight_decay, dropout=0.0, optimizer="sgd", lr=0.1,
        batch_size=BATCH_SIZE, epochs=1, patience=1, seed=MODEL_SEED, dtype=np.float64,
    )._build(N_FEATURES, n_out)
    for layer in model.layers_:
        # Nonzero biases exercise the forward bias addition and expose accidental bias L2.
        layer.b[:] = rng.normal(scale=0.1, size=layer.b.shape)
    if classification:
        y = np.arange(BATCH_SIZE, dtype=np.int64) % N_CLASSES
    else:
        y = rng.standard_normal(BATCH_SIZE, dtype=np.float64)

    # Both implementations store weights as (fan_out, fan_in). torch.tensor copies the values.
    weights = [torch.tensor(layer.W, device="cpu", requires_grad=True) for layer in model.layers_]
    biases = [torch.tensor(layer.b, device="cpu", requires_grad=True) for layer in model.layers_]
    torch_out = torch.tensor(X, device="cpu")
    torch_y = torch.tensor(y, device="cpu")
    torch_activation = {"relu": torch.relu, "tanh": torch.tanh, "sigmoid": torch.sigmoid}[activation]
    for weight, bias in zip(weights[:-1], biases[:-1]):
        torch_out = torch_activation(F.linear(torch_out, weight, bias))
    torch_out = F.linear(torch_out, weights[-1], biases[-1])
    if classification:
        data_loss = F.cross_entropy(torch_out, torch_y, reduction="mean")
    else:
        torch_out = torch_out.squeeze(-1)
        data_loss = 0.5 * F.mse_loss(torch_out, torch_y, reduction="mean")
    penalty = 0.5 * weight_decay * sum(weight.square().sum() for weight in weights)
    torch_loss = data_loss + penalty
    torch_loss.backward()

    numpy_out = model._forward(X, training=False)
    numpy_loss = model._loss_and_grads(X, y, training=False)
    tolerance = dict(rtol=RTOL, atol=ATOL, equal_nan=False)
    np.testing.assert_allclose(numpy_out, torch_out.detach().numpy(), err_msg="Output", **tolerance)
    np.testing.assert_allclose(numpy_loss, torch_loss.item(), err_msg="Total loss", **tolerance)

    errors = []
    for index, (layer, weight, bias) in enumerate(zip(model.layers_, weights, biases), start=1):
        torch_dW, torch_db = weight.grad.numpy(), bias.grad.numpy()
        np.testing.assert_allclose(layer.dW, torch_dW, err_msg=f"Layer {index} dW", **tolerance)
        np.testing.assert_allclose(layer.db, torch_db, err_msg=f"Layer {index} db", **tolerance)
        errors.append((np.abs(layer.dW - torch_dW).max(), np.abs(layer.db - torch_db).max()))
    return errors


def main():
    print("# Gradient Comparison Table")
    print()
    print(f"NumPy {np.__version__} and PyTorch {torch.__version__} on CPU shared a fixed batch of "
          f"{BATCH_SIZE} synthetic examples and their targets, as well as weights and nonzero biases. Both networks "
          "used ReLU in the two hidden layers, float64 floating-point values and dropout disabled.")
    print()
    print("The data loss was mean softmax cross-entropy for classification and half the mean "
          "squared error for regression. After averaging the data loss, both objectives added "
          "λ/2 × Σ‖W‖² summed over the weight matrices only. Gradients were measured before any optimizer update.")
    print()
    print("Each error is the largest elementwise absolute difference between the NumPy and "
          f"PyTorch gradients for that tensor. Passing requires elementwise agreement with "
          f"`atol={ATOL:g}` and `rtol={RTOL:g}`. Forward outputs and total loss also use these tolerances.")
    print()
    print("| Task | L2 λ | Layer (input → output) | Max abs. Δ weight gradient | Max abs. Δ bias gradient |")
    print("| --- | ---: | --- | ---: | ---: |")
    for task, n_out in (("classification", N_CLASSES), ("regression", 1)):
        widths = (N_FEATURES, *HIDDEN_SIZES, n_out)
        for weight_decay in WEIGHT_DECAYS:
            errors = check_agreement(task, "relu", weight_decay)
            for index, (weight_error, bias_error) in enumerate(errors, start=1):
                layer = f"{index} ({widths[index - 1]} → {widths[index]})"
                print(f"| {task.capitalize()} | {weight_decay:g} | {layer} "
                      f"| {weight_error:.3e} | {bias_error:.3e} |")


if __name__ == "__main__":
    main()
