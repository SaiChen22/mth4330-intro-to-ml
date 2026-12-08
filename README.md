# Multilayer Perceptrons: Mathematical Foundations, a From-Scratch Implementation, and a Three-Dataset Study

MTH 4330 (Fall 2026) final project — **Leo Chen, Sai Kaung San, Priyanshu Rana**

The repository includes a from-scratch NumPy MLP, benchmark results for all three datasets,
a layer-by-layer PyTorch gradient check, and studies on initialisation, depth, optimisers,
hyperparameters, and model errors. See the [experiment figures](#experiment-figures) and the
[study protocols](experiments/README.md).

## Project

We study a fully connected feedforward neural network (multilayer perceptron, MLP) trained by
backpropagation and mini-batch gradient methods, implement it ourselves, and evaluate it on three
datasets against baseline methods.

**Algorithm scope (from the approved proposal)**
- Activations: ReLU, tanh, sigmoid
- Losses: softmax cross-entropy (classification), squared error (regression)
- Regularisation: L2 weight decay, dropout, early stopping
- Optimisers: SGD, momentum, Adam
- Initialisation: Xavier / He

**Mathematical scope**
- Model and regularised objective; the zero-hidden-layer case is softmax/logistic regression
  (classification) or ridge regression (regression); L2 as a Gaussian MAP prior
- Matrix-form backpropagation and its cost
- Non-convexity; behaviour of SGD, momentum and Adam; learning-rate sensitivity
- Variance propagation, Xavier/He scaling, vanishing/exploding gradients, dead ReLUs
- Universal approximation (statement) and depth separation with composed tent maps

## Datasets

| Dataset | Source | Size | Task |
|---|---|---|---|
| Fashion-MNIST | Zalando; OpenML | 70,000 grayscale 28×28 images, 10 classes | multiclass image classification |
| Adult Census Income | UCI | 48,842 records, 14 mixed numeric/categorical features | binary classification of income > $50K (≈ 24 % positive) |
| California Housing | StatLib / scikit-learn | 20,640 block groups, 8 numeric features | regression of median house value |

After [setup](#setup), download the source datasets into `data/` with

```bash
python scripts/download_data.py
```

The loaders in `src/bench/data/` read them from `data/` and do all preprocessing (fit on the training split only).

## Baselines

The benchmarks use scikit-learn's logistic regression for classification, ridge regression for
regression, random forest, and histogram gradient boosting. The linear baselines correspond to
the zero-hidden-layer case. The [team decisions](docs/open-questions.md) record the change to
the planned RBF-kernel SVM/SVR baseline in item 20.

The PyTorch autograd comparison lives in [`src/reference/`](src/reference/).

## Evaluation protocol

| Dataset | Metrics |
|---|---|
| Fashion-MNIST | accuracy, macro-F1, confusion matrix |
| Adult | ROC-AUC, F1 (positive class), balanced accuracy, log-loss |
| California Housing | RMSE, MAE, R² |
| All | training time, parameter count |

- Every method uses the same fixed splits. Fashion-MNIST uses the official test set and a
  stratified validation holdout of 10% from the official training set. Adult and California Housing
  use stratified 70/15/15 splits.
- Preprocessing (scaling, one-hot encoding) fit on training data only.
- Hyperparameters are selected on the validation set before scoring on the test set.
- Benchmark results report the mean and sample standard deviation across five training seeds on one
  fixed test set per dataset. E2–E6 track validation results across five training seeds on their
  respective fixed validation sets.

## Experiments and results

| Study | Saved results |
|---|---|
| E1 · Three-dataset benchmark | [Benchmark JSON files](results/) |
| E2 · He vs. Xavier initialisation | [Gradient flow](results/e2/gradient_flow.png) · [Validation loss](results/e2/validation_loss.png) · [Measurements](results/e2/measurements.json) |
| E3 · Depth separation on composed tent maps | [Depth separation figure](results/e3/depth_separation.png) · [Measurements](results/e3/measurements.json) · [Synthetic data and predictions](results/e3/tent_map_data.npz) |
| E4 · SGD, momentum, and Adam | [Optimiser comparison](results/e4/optimizer_comparison.png) · [Measurements](results/e4/measurements.json) |
| E5 · Width and learning-rate sensitivity | [Sensitivity figure](results/e5/hyperparameter_sensitivity.png) · [Measurements](results/e5/measurements.json) |
| E6 · Failure analysis | [Fashion-MNIST confusion matrices](results/e6/fashion_validation_confusion.png) · [Changed-error gallery](results/e6/fashion_changed_errors.png) · [Adult error rates](results/e6/adult_validation_errors.png) · [Housing residuals](results/e6/housing_residuals_by_price_band.png) · [Measurements](results/e6/measurements.json) |

The E2–E6 measurement files contain the run settings and per-seed results. See the
[experiment index](experiments/README.md) for controls and findings.

## Experiment figures

### E2 · Initialisation and gradient flow

![Per-layer activation second moments and weight and bias gradient RMS for He and Xavier before training](results/e2/gradient_flow.png)

![Fashion-MNIST validation loss and paired He–Xavier differences over 1,000 updates](results/e2/validation_loss.png)

### E3 · Depth separation

![Composed tent map fits and validation RMSE for deep and shallow ReLU networks with matched parameter counts](results/e3/depth_separation.png)

### E4 · Optimiser comparison

![Fashion-MNIST validation loss for SGD, momentum, and Adam at three shared learning rates](results/e4/optimizer_comparison.png)

### E5 · Hyperparameter sensitivity

![Fashion-MNIST validation loss and accuracy across Adam learning rates and hidden-layer widths](results/e5/hyperparameter_sensitivity.png)

### E6 · Failure analysis

![Logistic Regression and MLP validation confusion matrices for Fashion-MNIST](results/e6/fashion_validation_confusion.png)

![Fashion-MNIST images illustrating errors corrected and introduced by the MLP](results/e6/fashion_changed_errors.png)

![Adult Census Income validation confusion matrices and false-positive and false-negative rates](results/e6/adult_validation_errors.png)

![California Housing validation residual distributions and RMSE for the MLP and histogram gradient boosting by observed price band](results/e6/housing_residuals_by_price_band.png)

## Correctness checks

Finite-difference gradient checking; agreement with PyTorch autograd on identical weights;
XOR; overfitting a tiny training sample.

The [Gradient Comparison Table](results/torch_gradient_comparison.md) reports per-layer weight
and bias gradient errors for a two-hidden-layer ReLU MLP on classification and regression batches.
To reproduce it after setup (including `requirements-reference.txt`), run:

```bash
python -m reference.torch_agreement
python -m pytest -q tests/test_torch_agreement.py
```

The test also checks tanh and sigmoid. Each activation and task is checked with L2 coefficients
of 0 and 0.1.

## Implementation rules

- Python >= 3.11. The MLP (layers, forward pass, backpropagation, losses, optimisers, initialisation,
  regularisation) is written by the team in **NumPy**, with **no automatic differentiation**.
- pandas and scikit-learn are used for data handling, preprocessing and baselines. Matplotlib produces the figures.
- Library implementations (baselines, references) are kept separate from our own code.

## Repository structure

```
.
├── README.md
├── pyproject.toml                package metadata; `pip install -e .` makes src/ importable
├── requirements.txt              core dependencies (pinned)
├── requirements-reference.txt    PyTorch, for correctness checks only
├── .gitignore
├── docs/
│   └── open-questions.md         team decisions (with dates) and items still open
├── src/
│   ├── mlp/                      our MLP (NumPy only)
│   │   ├── activations.py        ReLU, tanh, sigmoid
│   │   ├── losses.py             softmax cross-entropy, squared error, L2 penalty
│   │   ├── init.py               Xavier / He initialisation
│   │   ├── layers.py             fully connected layer, dropout
│   │   ├── optim.py              SGD, momentum, Adam
│   │   └── model.py              training (mini-batches, early stopping) and prediction
│   ├── bench/                    shared by every method
│   │   ├── data/                 fmnist.py, adult.py, housing.py (read data/, preprocess)
│   │   ├── splits.py             fixed train/validation/test splits
│   │   ├── metrics.py            per-dataset metrics
│   │   ├── runner.py             run a method over seeds
│   │   ├── results.py            save benchmark JSON and per-study measurements
│   │   ├── *_study.py            initialisation and depth experiments
│   │   ├── fashion_studies.py    optimiser and hyperparameter experiments
│   │   └── plotting.py           figures
│   ├── baselines/                scikit-learn linear and tree-based baselines
│   └── reference/                PyTorch autograd comparison
├── tests/                        gradient check, PyTorch agreement, XOR, tiny-sample overfit
├── scripts/                      download_data.py, reproduce_results.py, summarize_results.py
├── experiments/README.md         study protocols, status and results
├── data/                         downloaded datasets (not committed)
├── results/                      benchmark JSON, study measurements, figures and gradient table
└── report/                       LaTeX report (course ICML template)
```

## Setup

```bash
pip install -e .                            # installs requirements.txt; makes mlp, bench, baselines, reference importable
pip install -r requirements-reference.txt   # only for the PyTorch correctness check
```

Run the tests with `python -m pytest -q`.

## Reproducing results

```bash
python scripts/summarize_results.py                    # print the saved benchmark summaries
python scripts/reproduce_results.py fmnist adult housing  # rerun the three benchmarks
python scripts/reproduce_results.py e2 e3 e4 e5 e6       # regenerate study data and figures
```

Run these commands from the repository root. The benchmark and the dataset studies
(E2, E4, E5, and E6) use the files from `python scripts/download_data.py`. E3 generates its own
synthetic data and can be run separately with `python scripts/reproduce_results.py e3`.

## Milestones

| Item | Due |
|---|---|
| Project approval | September 18 (submitted) |
| Preliminary report (≤ 4 pages) | October 21 |
| Presentation (20–30 min) | final weeks of class |
| Final report (5–6 pages) | final exam day |

## References

1. D. E. Rumelhart, G. E. Hinton, R. J. Williams. Learning representations by back-propagating errors. *Nature*, 323:533–536, 1986.
2. X. Glorot, Y. Bengio. Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, 2010.
3. M. Telgarsky. Benefits of depth in neural networks. *COLT*, 2016.
