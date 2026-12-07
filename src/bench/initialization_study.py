"""Paired He and Xavier variance-scaling experiment on Fashion-MNIST."""

import json
from pathlib import Path

import numpy as np

from bench.data.fmnist import load_fmnist_train_val
from bench.plotting import plot_initialization_study
from mlp import optim
from mlp.model import MLP

SEEDS = (0, 1, 2, 3, 4)
SPLIT_SEED = 4330
HIDDEN_SIZES = (64,) * 8
BATCH_SIZE = 128
OPTIMIZER = "adam"
LEARNING_RATE = 1e-3
UPDATE_BUDGET = 1000
CHECKPOINTS = (*range(0, UPDATE_BUDGET, 100), UPDATE_BUDGET)
METHODS = ("he", "xavier")
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "results" / "e2"


def initial_models(n_features, n_classes, seed, rng):
    models = {
        method: MLP(
            hidden_sizes=HIDDEN_SIZES, activation="relu", task="classification", init=method,
            dropout=0.0, weight_decay=0.0, optimizer=OPTIMIZER, lr=LEARNING_RATE,
            batch_size=BATCH_SIZE, seed=seed, dtype=np.float32, epochs=1, patience=1,
        )._build(n_features, n_classes)
        for method in METHODS
    }
    for he, xavier in zip(models["he"].layers_, models["xavier"].layers_, strict=True):
        fan_out, fan_in = he.W.shape
        Z = rng.standard_normal(he.W.shape)
        he.W[:] = Z * np.sqrt(2.0 / fan_in)
        xavier.W[:] = Z * np.sqrt(2.0 / (fan_in + fan_out))
    return models


def initial_flow(model, X, y):
    logits = model._forward(X, training=False)
    # Each Dense layer caches its input, including the preceding post-ReLU activation.
    activations = [layer._H for layer in model.layers_] + [logits]
    second_moments = [np.square(h, dtype=np.float64).mean() for h in activations]
    model._loss_and_grads(X, y, training=False)
    return {
        "activation_second_moment": second_moments,
        "weight_gradient_rms": [np.sqrt(np.square(layer.dW, dtype=np.float64).mean())
                                for layer in model.layers_],
        "bias_gradient_rms": [np.sqrt(np.square(layer.db, dtype=np.float64).mean())
                              for layer in model.layers_],
    }


def run_pair(seed, X_train, y_train, X_val, y_val):
    init_seed, order_seed = np.random.SeedSequence(seed).spawn(2)
    order_rng = np.random.default_rng(order_seed)
    models = initial_models(X_train.shape[1], int(y_train.max()) + 1, seed,
                            np.random.default_rng(init_seed))
    optimizers = {method: optim.get(OPTIMIZER, LEARNING_RATE) for method in METHODS}
    params = {method: model._params() for method, model in models.items()}

    n_train = len(X_train)
    batches_per_epoch = (n_train + BATCH_SIZE - 1) // BATCH_SIZE
    order = order_rng.permutation(n_train)
    diagnostic_batch = order[:BATCH_SIZE]
    results = {}
    for method, model in models.items():
        results[method] = initial_flow(model, X_train[diagnostic_batch], y_train[diagnostic_batch])
        results[method]["validation_loss"] = [float(model._data_loss(X_val, y_val))]

    for update in range(1, UPDATE_BUDGET + 1):
        batch_number = (update - 1) % batches_per_epoch
        if update > 1 and batch_number == 0:
            order = order_rng.permutation(n_train)
        start = batch_number * BATCH_SIZE
        idx = order[start : start + BATCH_SIZE]
        X_batch, y_batch = X_train[idx], y_train[idx]
        for method, model in models.items():
            model._loss_and_grads(X_batch, y_batch)
            grads = [g for layer in model.layers_ for g in (layer.dW, layer.db)]
            optimizers[method].step(params[method], grads)
        if update in CHECKPOINTS:
            for method, model in models.items():
                results[method]["validation_loss"].append(float(model._data_loss(X_val, y_val)))

    return {"seed": seed, **results}


def main():
    X_train, y_train, X_val, y_val = load_fmnist_train_val(SPLIT_SEED)
    runs = []
    for seed in SEEDS:
        run = run_pair(seed, X_train, y_train, X_val, y_val)
        runs.append(run)
        he, xavier = (run[method]["validation_loss"][-1] for method in METHODS)
        print(f"Seed {seed} at update {UPDATE_BUDGET}: He {he:.5f}, Xavier {xavier:.5f}", flush=True)

    final = {method: np.array([run[method]["validation_loss"][-1] for run in runs])
             for method in METHODS}
    paired_differences = final["xavier"] - final["he"]
    results = {
        "settings": {
            "dataset": "Fashion-MNIST", "split_seed": SPLIT_SEED,
            "training_examples": len(X_train), "validation_examples": len(X_val),
            "hidden_sizes": HIDDEN_SIZES, "activation": "relu", "dtype": "float32",
            "batch_size": BATCH_SIZE, "optimizer": OPTIMIZER, "learning_rate": LEARNING_RATE,
            "update_budget": UPDATE_BUDGET, "checkpoints": CHECKPOINTS,
            "initialization_draws": "shared standard normal matrices, one per layer and seed",
            "diagnostic_batch": "the first training batch of each seed, before any update",
            "dropout": 0.0, "weight_decay": 0.0, "early_stopping": False,
        },
        "runs": runs,
        "final_validation_loss": {
            method: {"mean": values.mean(), "sample_sd": values.std(ddof=1)}
            for method, values in final.items()
        },
        "final_paired_xavier_minus_he": {
            "by_seed": paired_differences.tolist(), "mean": paired_differences.mean(),
            "sample_sd": paired_differences.std(ddof=1),
        },
    }
    # Reject non-finite measurements before publishing the figures or data.
    encoded_results = json.dumps(results, indent=2, allow_nan=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_initialization_study(results, OUTPUT_DIR)
    (OUTPUT_DIR / "measurements.json").write_text(encoded_results + "\n", encoding="utf-8")
    print(f"Wrote E2 figures and measurements to {OUTPUT_DIR}")
