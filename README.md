# Multilayer Perceptrons: Mathematical Foundations, a From-Scratch Implementation, and a Three-Dataset Study

MTH 4330 (Fall 2026) final project — **Leo Chen, Sai Kaung San, Priyanshu Rana**

> **Status: in progress.** Done: the NumPy MLP (layers, losses, optimisers, initialisation, training),
> the three dataset loaders, metrics, runner, results files, the ridge baseline and the unit tests.
> Not done yet: the other baselines, tuning, and the full experiments.
> Team decisions, and the items still open, are in [`docs/open-questions.md`](docs/open-questions.md).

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

Data is not committed to this repository. Download the raw files into `data/` with

```bash
python scripts/download_data.py
```

The loaders in `src/bench/data/` read them from `data/` and do all preprocessing (fit on the training split only).

## Baselines

All from scikit-learn: softmax/logistic regression (classification) and ridge regression (regression),
i.e. the no-hidden-layer MLP; random forest; histogram gradient boosting. The RBF-kernel SVM/SVR
of the approval was dropped (`docs/open-questions.md` #20).

PyTorch and scikit-learn's `MLPClassifier`/`MLPRegressor` are used **only** as correctness references,
kept in a separate directory (`src/reference/`).

## Evaluation protocol

| Dataset | Metrics |
|---|---|
| Fashion-MNIST | accuracy, macro-F1, confusion matrix |
| Adult | ROC-AUC, F1 (positive class), balanced accuracy, log-loss |
| California Housing | RMSE, MAE, R² |
| All | training time, parameter count |

- Identical fixed train/validation/test splits for every method: official test set for Fashion-MNIST;
  stratified 70/15/15 otherwise.
- Preprocessing (scaling, one-hot encoding) fit on training data only.
- Hyperparameters tuned on the validation set with comparable budgets.
- Results reported as mean ± s.d. over 5 random seeds.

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
- pandas and scikit-learn are used for data handling, preprocessing and baselines; matplotlib for figures.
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
│   │   ├── results.py            save/load results as results/<dataset>_<method>.json
│   │   └── plotting.py           figures
│   ├── baselines/                scikit-learn baselines (linear.py: ridge so far)
│   └── reference/                PyTorch / scikit-learn MLP, correctness checks only
├── tests/                        gradient check, PyTorch agreement, XOR, tiny-sample overfit
├── scripts/                      download_data.py, reproduce_results.py, summarize_results.py
├── experiments/README.md         planned experiments
├── data/                         downloaded datasets (not committed)
├── results/                      experiment outputs (one JSON per dataset and method)
└── report/                       LaTeX report (course ICML template)
```

## Setup

```bash
pip install -e .                            # installs requirements.txt; makes mlp, bench, baselines, reference importable
pip install -r requirements-reference.txt   # only for the PyTorch correctness check
```

Tests: `pytest`.

## Reproducing results

```bash
python scripts/download_data.py
python scripts/reproduce_results.py      # writes results/<dataset>_<method>.json
python scripts/summarize_results.py      # prints the tables from results/*.json
```

Currently the script runs only the California Housing pilot (ridge vs. our MLP).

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
