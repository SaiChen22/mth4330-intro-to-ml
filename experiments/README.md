# Experiments

Planned experiments, taken from the approved proposal and the project guidelines.
Owners, commands and settings are filled in once decided (see `docs/open-questions.md`).

| # | Experiment | What is measured | Source | Owner | Status |
|---|---|---|---|---|---|
| 1 | Three-dataset comparison: our MLP vs. every baseline | dataset metrics, training time, parameter count; mean ± s.d. over 5 seeds | approval §4–5 | | [Original benchmark](../results/) · [Expanded MLP rerun](#e1-expanded-mlp-grid) |
| 2 | [Initialisation and gradient flow: Xavier vs. He scaling](#e2-initialisation-and-gradient-flow) | activation second moments, gradient RMS, validation loss | approval §2 | Sai Kaung San | complete |
| 3 | [Depth separation with composed tent maps](#e3-depth-separation) | exact representation and learned fits at matched parameter counts | approval §2 | Sai Kaung San | complete |
| 4 | [Optimisation with SGD, momentum, and Adam](#e4-optimizer-comparison) | validation curves at three common learning rates | approval §2 | Sai Kaung San | complete |
| 5 | [Hyperparameter sensitivity](#e5-hyperparameter-sensitivity) | validation cross-entropy and accuracy across a width and learning-rate grid | guidelines (final report §6, failure analysis) | Sai Kaung San | complete |
| 6 | [Failure analysis](#e6-failure-analysis) | changed Fashion-MNIST errors, Adult false positives and negatives, and Housing residuals by observed price | guidelines (failure analysis) | | complete |

Correctness checks (gradient check, PyTorch agreement, XOR, tiny-sample overfit) live in `tests/`.

## E1 Expanded MLP grid

From the repository root, with the three datasets in `data/`, run

```bash
python scripts/reproduce_results.py e1
```

The rerun uses the original E1 splits (seed 4330), data preprocessing, ReLU, He initialization,
Adam, batch size 128, and early stopping (50 epochs maximum, patience 5). L2 and dropout are both
0. Each dataset uses 12 configurations combining 1, 2, or 3 hidden layers, a shared layer width
of 64 or 128, and a learning rate of 0.001 or 0.01.

The validation score is averaged over tuning seeds 0–2 for each configuration. Selection uses
accuracy on Fashion-MNIST, ROC-AUC on Adult, and RMSE on California Housing. Each selected model
is refit using seeds 0–4 for the test-set mean and sample standard deviation. The expanded tuning
budget applies to the MLP, and comparisons use the original saved baseline scores.

Test results are reported as mean ± sample standard deviation over five training seeds.

| Dataset and primary metric | Selected depth / width / learning rate | Original MLP | Expanded-grid MLP | Original histogram gradient boosting |
|---|---|---:|---:|---:|
| Fashion-MNIST accuracy | 1 / 128 / 0.001 | 88.59% ± 0.41 pp | 88.48% ± 0.35 pp | 89.24% ± 0.08 pp |
| Adult ROC-AUC | 3 / 64 / 0.01 | 0.9101 ± 0.0008 | 0.9099 ± 0.0007 | 0.9258 ± 0.0004 |
| California Housing RMSE (USD) | 3 / 64 / 0.01 | $54,479 ± $1,876 | $53,896 ± $392 | $48,013 ± $200 |

- [Validation grid and per-seed test measurements](../results/e1/measurements.json)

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

## E6 Failure analysis

E6 uses the fixed validation splits (split seed 4330) and the selected benchmark configurations
for all three datasets. It refits on the training data with seeds 0–4 and uses the validation data
for the MLP's existing early stopping and for analysis. The results describe these validation
splits and training runs.

On Fashion-MNIST, the two classes are selected from the seed-0 Logistic Regression validation
confusion matrix by maximising the sum of the two off-diagonal counts for a class pair. Counts
cover all examples whose true label is one of the selected classes, including misclassifications
to other labels. A corrected error is a wrong Logistic Regression prediction that the MLP gets
right. An introduced error is a right Logistic Regression prediction that the MLP gets wrong.
The gallery shows the first three matching validation rows in each class and transition group
for seed 0. The saved data include all five seeds' confusion matrices, transition counts and
paired predictions.

The selected pair was **T-shirt/top and Shirt**. Logistic Regression confused them 135 times
across both directions (52 and 83), compared with 104 times for the seed-0 MLP (48 and 56).

| True class | Validation images | Logistic Regression errors | MLP corrected | MLP introduced | MLP errors |
|---|---:|---:|---:|---:|---:|
| T-shirt/top | 600 | 104 | 51 | 27 | 80 |
| Shirt | 600 | 234 | 96 | 33 | 171 |

On Adult Census Income, Logistic Regression and the MLP use their default binary decision
threshold of 0.5. For the positive class (income above \$50k), an error is a false negative.
For the negative class, an error is a false positive. The left two panels show seed-0 confusion
matrices and percentages within each observed income class. The right panel compares the
mean and sample standard deviation of each error rate across the five seeds.

| Adult validation error (seed 0) | Class support | Logistic Regression errors | MLP corrected | MLP introduced | MLP errors |
|---|---:|---:|---:|---:|---:|
| False positive (observed income ≤\$50k) | 5,573 | 409 | 80 | 94 | 423 |
| False negative (observed income >\$50k) | 1,753 | 693 | 121 | 74 | 646 |

Across all five seeds, mean false-positive rates were 7.34% for Logistic Regression and 6.73%
for the MLP. Mean false-negative rates were 39.53% and 40.33%, respectively. The MLP reduced
false negatives at seed 0, while its five-seed mean was slightly higher than the baseline and
its false-negative rate varied by 4.54 percentage points (sample SD).

For California Housing, the residual is predicted minus observed median house value. The six
bands use $100,000 intervals up through $500,000, with a top band for values at or above
$500,000. The upper panel uses seed-0 residuals and the lower panel uses the per-seed RMSE mean
and sample standard deviation. Each band's contribution to the overall MSE gap is its paired
sum of squared errors (MLP minus boosting) divided by the number of validation rows.

Across five seeds, mean validation RMSE was $52.91k for the MLP and $46.35k for Histogram
Gradient Boosting. The largest within-band RMSE gap was $11.83k in the $500k-and-up band
(132 rows). The $100k–under-$200k band contributed the most to the overall MSE gap (25.7%),
with 1,259 of the 3,096 validation rows. Both models overpredicted the lower observed bands and
underpredicted the higher bands on average.

```bash
python scripts/reproduce_results.py e6
```

- [Fashion-MNIST validation confusion matrices](../results/e6/fashion_validation_confusion.png)
- [Fashion-MNIST example gallery](../results/e6/fashion_changed_errors.png)
- [Adult Census Income confusion matrices and error rates](../results/e6/adult_validation_errors.png)
- [California Housing price-band residuals](../results/e6/housing_residuals_by_price_band.png)
- [Counts, residual summaries and settings](../results/e6/measurements.json)
- [Fashion-MNIST paired predictions](../results/e6/fashion_validation_predictions.npz)
- [Adult Census Income paired predictions](../results/e6/adult_validation_predictions.npz)
- [California Housing paired residuals](../results/e6/housing_validation_residuals.npz)
