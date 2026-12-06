# Gradient Comparison Table

NumPy 2.4.6 and PyTorch 2.15.0 on CPU shared a fixed batch of 8 synthetic examples and their targets, as well as weights and nonzero biases. Both networks used ReLU in the two hidden layers, float64 floating-point values and dropout disabled.

The data loss was mean softmax cross-entropy for classification and half the mean squared error for regression. After averaging the data loss, both objectives added λ/2 × Σ‖W‖² summed over the weight matrices only. Gradients were measured before any optimizer update.

Each error is the largest elementwise absolute difference between the NumPy and PyTorch gradients for that tensor. Passing requires elementwise agreement with `atol=1e-12` and `rtol=1e-10`. Forward outputs and total loss also use these tolerances.

| Task | L2 λ | Layer (input → output) | Max abs. Δ weight gradient | Max abs. Δ bias gradient |
| --- | ---: | --- | ---: | ---: |
| Classification | 0 | 1 (5 → 6) | 0.000e+00 | 5.551e-17 |
| Classification | 0 | 2 (6 → 4) | 0.000e+00 | 2.776e-17 |
| Classification | 0 | 3 (4 → 3) | 0.000e+00 | 5.551e-17 |
| Classification | 0.1 | 1 (5 → 6) | 0.000e+00 | 5.551e-17 |
| Classification | 0.1 | 2 (6 → 4) | 0.000e+00 | 2.776e-17 |
| Classification | 0.1 | 3 (4 → 3) | 0.000e+00 | 5.551e-17 |
| Regression | 0 | 1 (5 → 6) | 0.000e+00 | 0.000e+00 |
| Regression | 0 | 2 (6 → 4) | 0.000e+00 | 2.776e-17 |
| Regression | 0 | 3 (4 → 1) | 0.000e+00 | 0.000e+00 |
| Regression | 0.1 | 1 (5 → 6) | 0.000e+00 | 0.000e+00 |
| Regression | 0.1 | 2 (6 → 4) | 0.000e+00 | 2.776e-17 |
| Regression | 0.1 | 3 (4 → 1) | 0.000e+00 | 0.000e+00 |
