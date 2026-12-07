"""Fixed-budget Fashion-MNIST optimizer (E4) and hyperparameter (E5) studies."""

from hashlib import sha256

import numpy as np

from bench.data import data_path
from bench.data.fmnist import load_fmnist_train_val
from bench.fixed_budget import BATCH_SEED_SALT, SEEDS, batch_schedule, train_fixed_budget
from bench.plotting import plot_optimizer_study, plot_sensitivity_study
from bench.results import save_measurements, summarise
from mlp.losses import softmax_cross_entropy
from mlp.model import MLP

SPLIT_SEED = 4330
BATCH_SIZE = 128
CHECKPOINTS = tuple(range(0, 601, 100))
OPTIMIZERS = ("sgd", "momentum", "adam")
OPTIMIZER_RATES = (0.001, 0.01, 0.05)
SENSITIVITY_WIDTHS = (64, 128)
SENSITIVITY_RATES = (0.001, 0.01)
MOMENTUM = 0.9


def study_configs(experiment):
    if experiment == "e4":
        return [{"width": 64, "optimizer": optimizer, "learning_rate": lr}
                for optimizer in OPTIMIZERS for lr in OPTIMIZER_RATES]
    if experiment == "e5":
        return [{"width": width, "optimizer": "adam", "learning_rate": lr}
                for width in SENSITIVITY_WIDTHS for lr in SENSITIVITY_RATES]
    raise ValueError(f"Unknown Fashion-MNIST study {experiment!r}")


def build_model(config, seed, n_features, n_classes):
    return MLP(
        hidden_sizes=(config["width"],) * 2, task="classification", activation="relu", init="he",
        optimizer=config["optimizer"], lr=config["learning_rate"], momentum=MOMENTUM,
        dropout=0.0, weight_decay=0.0, batch_size=BATCH_SIZE, epochs=1, patience=1, seed=seed,
        dtype=np.float32,
    )._build(n_features, n_classes)


def run_study(experiment):
    configs = study_configs(experiment)
    X_train, y_train, X_val, y_val = load_fmnist_train_val(SPLIT_SEED)
    n_features, n_classes = X_train.shape[1], int(y_train.max()) + 1
    runs = [{**config, "per_seed": []} for config in configs]

    def validate(model):
        logits = model._forward(X_val, training=False)
        loss, _ = softmax_cross_entropy(logits, y_val)
        return {"cross_entropy": float(loss), "accuracy": float(np.mean(logits.argmax(axis=1) == y_val))}

    for seed in SEEDS:
        batches = batch_schedule(len(X_train), BATCH_SIZE, CHECKPOINTS[-1], seed)
        for config, run in zip(configs, runs, strict=True):
            model = build_model(config, seed, n_features, n_classes)
            run["n_parameters"] = model.n_parameters()
            history = train_fixed_budget(model, X_train, y_train, batches, CHECKPOINTS, validate)
            run["per_seed"].append({"seed": seed, "validation_metrics": history})
        print(f"{experiment.upper()} seed {seed}: completed all {len(configs)} configurations", flush=True)

    for run in runs:
        run["final_mean_sd"] = summarise([seed_run["validation_metrics"][-1] for seed_run in run["per_seed"]])

    training_files = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz")
    measurements = {
        "settings": {"dataset": "Fashion-MNIST", "split_seed": SPLIT_SEED, "seeds": SEEDS,
                     "batch_seed_salt": BATCH_SEED_SALT, "numpy_version": np.__version__,
                     "training_examples": len(X_train), "validation_examples": len(X_val),
                     "input_preprocessing": "flatten pixels and divide by 255",
                     "source_sha256": {name: sha256(data_path(name).read_bytes()).hexdigest()
                                       for name in training_files},
                     "hidden_layers": 2, "activation": "relu", "initialization": "he normal, zero biases",
                     "dtype": "float32", "batch_size": BATCH_SIZE, "update_budget": CHECKPOINTS[-1],
                     "checkpoints": CHECKPOINTS, "momentum": MOMENTUM, "adam_betas": [0.9, 0.999],
                     "adam_epsilon": 1e-8, "dropout": 0.0, "weight_decay": 0.0, "early_stopping": False},
        "runs": runs,
    }
    output_dir = save_measurements(experiment, measurements)
    if experiment == "e4":
        plot_optimizer_study(measurements, output_dir)
    else:
        plot_sensitivity_study(measurements, output_dir)
