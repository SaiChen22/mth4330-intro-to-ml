# Experiments

Planned experiments, taken from the approved proposal and the project guidelines.
Owners, commands and settings are filled in once decided (see `docs/open-questions.md`).

| # | Experiment | What is measured | Source | Owner | Status |
|---|---|---|---|---|---|
| 1 | Three-dataset comparison: our MLP vs. every baseline | dataset metrics, training time, parameter count; mean ± s.d. over 5 seeds | approval §4–5 | | [results available](../results/) |
| 2 | [Initialisation and gradient flow: Xavier vs. He scaling](#e2-initialisation-and-gradient-flow) | activation second moments, gradient RMS, validation loss | approval §2 | Sai Kaung San | complete |
| 3 | [Depth separation with composed tent maps](#e3-depth-separation) | exact representation and learned fits at matched parameter counts | approval §2 | Sai Kaung San | complete |
| 4 | [Optimisation with SGD, momentum, and Adam](#e4-optimizer-comparison) | validation curves at three common learning rates | approval §2 | Sai Kaung San | complete |
| 5 | [Hyperparameter sensitivity](#e5-hyperparameter-sensitivity) | validation cross-entropy and accuracy across a width and learning-rate grid | guidelines (final report §6, failure analysis) | Sai Kaung San | complete |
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

## E3 Depth separation

For `k = 1, …, 5`, the target is `t(x) = 2 min(x, 1 − x)` composed `k` times. The deep ReLU
network has `k` hidden layers of width 2. The shallow network has one hidden layer of width `2k`.
Each has exactly `6k + 1` parameters. The deep construction uses `ReLU(2x) − 2 ReLU(2x − 1)`
for one tent map and composes those blocks. The target has `2^k` linear pieces, and the shallow
network has at most `2k + 1` pieces, so exact separation holds on `[0, 1]` for `k ≥ 3`.

The fitted models start from He weights with zero biases. Each uses five paired training seeds,
512 synthetic training points, a disjoint 512-point validation grid, and 1,200 Adam updates at
learning rate `0.001` and batch size 64. The fitted RMSE measures how this training procedure learns
the target. The constructed network directly tests representational capacity.

The construction matched all 2,049 grid points exactly for every `k`. At `k = 4`, both networks
had 25 parameters. The mean fitted validation RMSE was 0.28879 for deep and 0.28904 for shallow,
close to the 0.28864 RMSE of the training-mean predictor. Under this budget, the random-start fits
learned little of the oscillatory target even when their architecture could represent it.

- [Depth separation figure](../results/e3/depth_separation.png)
- [Per-seed RMSE curves and settings](../results/e3/measurements.json)
- [Synthetic inputs, targets, and final predictions](../results/e3/tent_map_data.npz)

## E4 Optimizer comparison

SGD, heavy-ball momentum (`μ = 0.9`), and Adam each use the same three learning rates
`{0.001, 0.01, 0.05}`. All nine configurations use the same two-layer, width-64 ReLU architecture.
Within a seed, the runs start from identical He weights and see the same minibatches in the same
order. Each run uses its own optimizer state and exactly 600 updates of batch size 128.

At update 600, Adam had the lowest mean validation cross-entropy at the two smaller learning
rates, and momentum had the lowest at 0.05. The best grid results for momentum and Adam were
close (0.41630 at 0.05 and 0.41659 at 0.001). SGD's best grid result was 0.48837 at 0.05.

- [Optimizer comparison figure](../results/e4/optimizer_comparison.png)
- [Per-seed validation curves and settings](../results/e4/measurements.json)

## E5 Hyperparameter sensitivity

The Adam grid is width `{64, 128}` × learning rate `{0.001, 0.01}`, matching the project MLP
grid. The two hidden layers share the chosen width. At each width, learning-rate runs share
initial weights and batch order within each seed. Across widths, all other training settings and
the 600-update budget match. The figure reports final validation cross-entropy and accuracy.

Width 128 and learning rate 0.001 had the lowest mean validation cross-entropy (0.38555 ± 0.00852)
and highest mean validation accuracy (86.19% ± 0.47 percentage points) in this grid.

E4 and E5 use the fixed Fashion-MNIST split (seed 4330, 54,000 training and 6,000 validation
examples) and five seeds `0–4`. Validation metrics are recorded at update zero and every 100
updates on the full fixed validation set. All error bars and shaded bands for E3–E5 represent
±1 sample standard deviation across the training seeds.

- [Hyperparameter sensitivity figure](../results/e5/hyperparameter_sensitivity.png)
- [Per-seed validation curves and settings](../results/e5/measurements.json)

Reproduce E3–E5 from the repository root with the Fashion-MNIST training files in `data/`.

```bash
python scripts/reproduce_results.py e3 e4 e5
```
