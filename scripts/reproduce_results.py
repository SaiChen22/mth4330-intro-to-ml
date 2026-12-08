"""Reproduce every result reported in the report.

Guideline: the repository must contain commands that reproduce the reported results.
Run (after scripts/download_data.py):

    python scripts/reproduce_results.py                      # all datasets, all methods
    python scripts/reproduce_results.py adult --methods rf mlp
    python scripts/reproduce_results.py e1                   # expanded E1 MLP grid
    python scripts/reproduce_results.py e2                   # He vs. Xavier initialization study
    python scripts/reproduce_results.py e3 e4 e5             # depth, optimizers and hyperparameter sensitivity
    python scripts/reproduce_results.py e6                   # validation failure analysis

Protocol (docs/open-questions.md #6, #8, #9): for every dataset and method, each configuration of
the grid below is fit with seed 0 and scored on the validation set (accuracy for Fashion-MNIST,
ROC-AUC for Adult, RMSE for Housing); the best one is rerun with seeds 0-4 and scored on the
test set. Only the MLP gets the validation set during fitting (early stopping).
Results go to results/<dataset>_<method>.json; print the tables with scripts/summarize_results.py.

The optional e1 rerun expands only the MLP grid and writes results/e1/measurements.json.
"""

import argparse
import time
from statistics import mean

from baselines.hist_gradient_boosting import hist_gradient_boosting
from baselines.linear import ridge
from baselines.logistic import logistic
from baselines.random_forest import random_forest
from bench.data.adult import load_adult
from bench.data.fmnist import load_fmnist
from bench.data.housing import load_housing
from bench.metrics import binary_metrics, multiclass_metrics, regression_metrics
from bench.results import save, save_measurements
from bench.runner import run, tune
from mlp.model import MLP

SEEDS = range(5)
E1_TUNING_SEEDS = (0, 1, 2)

# dataset: loader, task, validation metric for selection, test metrics, probabilities needed, classes
DATASETS = {
    "housing": (load_housing, "regression", "rmse", regression_metrics, False, None),
    "adult": (load_adult, "classification", "roc_auc", binary_metrics, True, None),
    "fmnist": (load_fmnist, "classification", "accuracy", multiclass_metrics, False, 10),
}

# One grid per method: a list of configurations (3 values, MLP 2 x 2).
LINEAR_GRID = {"regression": [{"alpha": a} for a in (0.01, 1, 100)],
               "classification": [{"C": c} for c in (0.01, 0.1, 1)]}
RF_GRID = [{"max_depth": d} for d in (5, 10, 20)]
HGB_GRID = [{"learning_rate": lr} for lr in (0.03, 0.1, 0.3)]
MLP_GRID = [{"width": w, "lr": lr} for w in (64, 128) for lr in (1e-3, 1e-2)]
MLP_FIXED = dict(activation="relu", init="he", weight_decay=0.0, dropout=0.0, optimizer="adam",
                 batch_size=128, epochs=50, patience=5)


def methods(dataset, task):
    """{name: (make(config, seed), grid, use_validation)} for one dataset."""
    linear = (lambda c, s: ridge(c["alpha"])) if task == "regression" else (lambda c, s: logistic(c["C"], s))
    float_type = "float32" if dataset == "fmnist" else "float64"  # float32 allowed for large runs (#10)
    return {
        "ridge" if task == "regression" else "logistic": (linear, LINEAR_GRID[task], False),
        "rf": (lambda c, s: random_forest(task, c["max_depth"], s), RF_GRID, False),
        "hgb": (lambda c, s: hist_gradient_boosting(task, c["learning_rate"], s), HGB_GRID, False),
        "mlp": (
            lambda c, s: MLP(hidden_sizes=(c["width"],) * c.get("depth", 2), task=task,
                             lr=c["lr"], seed=s, dtype=float_type, **MLP_FIXED),
            MLP_GRID, True,
        ),
    }


def run_expanded_e1():
    """Tune the MLP over depth, width and learning rate on the original E1 splits."""
    grid = [dict(config, depth=depth) for depth in (1, 2, 3) for config in MLP_GRID]
    results = {}
    for dataset, (load, task, select, metrics_fn, needs_proba, n_classes) in DATASETS.items():
        start = time.perf_counter()
        data = load()
        make, _, use_val = methods(dataset, task)["mlp"]
        scores_by_seed = []
        for seed in E1_TUNING_SEEDS:
            _, scores = tune(make, grid, data, select, use_val, seed=seed)
            scores_by_seed.append(scores)
            print(f"{dataset}: tuning seed {seed} complete", flush=True)

        candidates = [
            {"config": config, "validation_scores": list(scores), "mean_validation_score": mean(scores)}
            for config, scores in zip(grid, zip(*scores_by_seed))
        ]
        pick = min if select == "rmse" else max
        best = pick(candidates, key=lambda candidate: candidate["mean_validation_score"])["config"]
        results[dataset] = run(
            lambda seed: make(best, seed), data, metrics_fn, SEEDS, use_val,
            use_proba=needs_proba, n_classes=n_classes,
            hyperparameters={
                "selected": best,
                **MLP_FIXED,
                "tuning": {"metric": select, "seeds": E1_TUNING_SEEDS, "candidates": candidates},
            },
        )
        print(f"{dataset}: {best}  {time.perf_counter() - start:.0f}s", flush=True)
    output_dir = save_measurements("e1", {"method": "mlp", "split_seed": 4330, "datasets": results})
    print(output_dir / "measurements.json", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=list(DATASETS),
                        choices=[*DATASETS, "e1", "e2", "e3", "e4", "e5", "e6"])
    parser.add_argument("--methods", nargs="*", help="subset of: ridge logistic rf hgb mlp")
    args = parser.parse_args()

    for dataset in args.datasets:
        if dataset == "e1":
            run_expanded_e1()
            continue
        if dataset == "e2":
            from bench.initialization_study import main as run_initialization_study

            run_initialization_study()
            continue
        if dataset == "e3":
            from bench.depth_study import main as run_depth_study

            run_depth_study()
            continue
        if dataset in ("e4", "e5"):
            from bench.fashion_studies import run_study

            run_study(dataset)
            continue
        if dataset == "e6":
            from bench.failure_analysis import main as run_failure_analysis

            run_failure_analysis()
            continue
        load, task, select, metrics_fn, needs_proba, n_classes = DATASETS[dataset]
        data = load()
        for name, (make, grid, use_val) in methods(dataset, task).items():
            if args.methods and name not in args.methods:
                continue
            start = time.perf_counter()
            best, scores = tune(make, grid, data, select, use_val)
            result = run(lambda s: make(best, s), data, metrics_fn, SEEDS, use_val,
                         use_proba=needs_proba, n_classes=n_classes,
                         hyperparameters={"selected": best, **(MLP_FIXED if name == "mlp" else {}),
                                          "tuning": {"metric": select, "configs": grid, "val_scores": scores}})
            print(f"{dataset:8s}{name:10s}{best}  {time.perf_counter() - start:6.0f}s  -> {save(dataset, name, result)}", flush=True)


if __name__ == "__main__":
    main()
