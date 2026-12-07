# Experiments

Planned experiments, taken from the approved proposal and the project guidelines.
Owners, commands and settings are filled in once decided (see `docs/open-questions.md`).

| # | Experiment | What is measured | Source | Owner | Status |
|---|---|---|---|---|---|
| 1 | Three-dataset comparison: our MLP vs. every baseline | dataset metrics, training time, parameter count; mean ± s.d. over 5 seeds | approval §4–5 | | not started |
| 2 | [Initialisation and gradient flow: Xavier vs. He scaling](#e2-initialisation-and-gradient-flow) | activation second moments, gradient RMS, validation loss | approval §2 | Sai | complete |
| 3 | Depth separation with composed tent maps tᵏ | deep vs. shallow networks tested empirically at fixed parameter count | approval §2 | | not started |
| 4 | Optimisation: SGD, momentum, Adam | behaviour of each optimiser; learning-rate sensitivity | approval §2 | | not started |
| 5 | Sensitivity to important choices | results across a sensible range of hyperparameters | guidelines (final report §6, failure analysis) | | not started |
| 6 | Failure analysis | error patterns across datasets and baselines (e.g. Fashion-MNIST confusion matrix) | guidelines (failure analysis) | | not started |

Correctness checks (gradient check, PyTorch agreement, XOR, tiny-sample overfit) live in `tests/`.

## E2 Initialisation and gradient flow

From the repository root, with the Fashion-MNIST training files in `data/`, run

```bash
python scripts/reproduce_results.py e2
```

The experiment uses the fixed Fashion-MNIST split (seed 4330, 54,000 training and 6,000 validation
examples) and a float32 ReLU MLP with eight hidden layers of width 64. For each training seed 0–4,
the two networks share a standard-normal matrix `Z` at every layer. He uses
`Z × sqrt(2 / fan_in)` and Xavier uses `Z × sqrt(2 / (fan_in + fan_out))`. This compares the two
variance rules under a common normal distribution. The general-purpose `xavier` initializer in
`src/mlp/init.py` draws from a uniform distribution.

Both runs in each pair share one sequence of shuffled minibatches (batch size 128). Each run has
its own Adam state, the same learning rate of `0.001`, and exactly 1,000 updates. Biases start at
zero. Dropout, L2, and early stopping are disabled. Cross-entropy is evaluated on the same full
validation split at update zero and every 100 updates.

The first training batch in each pair supplies the diagnostics before update one. The activation
second moment is the mean of squared post-ReLU activations over examples and units, with the
input pixels and output logits included as endpoints. Each gradient RMS is the square root of
the mean of squared entries in the corresponding weight or bias gradient of the mean batch loss.
The validation loss bands show ±1 sample SD across the five seeds on the fixed validation set.
The paired difference is Xavier loss minus He loss at the same update and seed.

Before training, the mean activation second moment at hidden layer 8 was 0.22990 with He and
0.00166 with Xavier. The first-layer weight gradient RMS was 0.01224 with He and 0.000663 with
Xavier. At update 1,000, the mean validation loss was 0.38731 ± 0.01517 with He and
0.40231 ± 0.03255 with Xavier. The mean paired difference was +0.01501 (sample SD 0.02661).
He ended with lower validation loss in three of the five pairs.

- [Gradient flow figure](../results/e2/gradient_flow.png)
- [Validation loss figure](../results/e2/validation_loss.png)
- [Per-seed measurements and settings](../results/e2/measurements.json)
