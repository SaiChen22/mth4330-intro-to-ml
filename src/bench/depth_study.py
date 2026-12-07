"""Compare matched parameter counts on composed tent maps for E3."""

import numpy as np

from bench.fixed_budget import BATCH_SEED_SALT, SEEDS, batch_schedule, train_fixed_budget
from bench.plotting import plot_depth_study
from bench.results import save_measurements, summarise
from mlp.model import MLP

COMPOSITIONS = (1, 2, 3, 4, 5)
DISPLAY_DEPTH = 4
N_SAMPLES = 512
PLOT_POINTS = 2049
BATCH_SIZE = 64
CHECKPOINTS = (0, 100, 300, 600, 900, 1200)
LEARNING_RATE = 1e-3


def tent_map(x, compositions):
    """Apply t(x) = 2 min(x, 1-x) repeatedly on [0, 1]."""
    for _ in range(compositions):
        x = 2 * np.minimum(x, 1 - x)
    return x


def build_model(hidden_sizes, seed):
    return MLP(
        hidden_sizes=hidden_sizes, task="regression", activation="relu", init="he",
        optimizer="adam", lr=LEARNING_RATE, batch_size=BATCH_SIZE, epochs=1,
        patience=1, seed=seed, dtype=np.float64,
    )._build(1, 1)


def exact_tent_model(compositions):
    """Build one width-two ReLU layer per tent map, fusing the linear maps between them."""
    model = build_model((2,) * compositions, seed=0)
    for layer in model.layers_[:-1]:
        layer.W[:] = [[2], [2]] if layer.W.shape[1] == 1 else [[2, -4], [2, -4]]
        layer.b[:] = [0, -1]
    model.layers_[-1].W[:] = [[1, -2]]
    return model


def main():
    train_x = ((np.arange(N_SAMPLES) + 0.25) / N_SAMPLES)[:, None]
    val_x = ((np.arange(N_SAMPLES) + 0.75) / N_SAMPLES)[:, None]
    grid_x = np.linspace(0, 1, PLOT_POINTS)[:, None]
    batches = {seed: batch_schedule(len(train_x), BATCH_SIZE, CHECKPOINTS[-1], seed) for seed in SEEDS}
    arrays = {"train_x": train_x[:, 0], "validation_x": val_x[:, 0], "grid_x": grid_x[:, 0]}
    runs = []
    for k in COMPOSITIONS:
        train_y = tent_map(train_x[:, 0], k)
        val_y = tent_map(val_x[:, 0], k)
        grid_y = tent_map(grid_x[:, 0], k)
        exact = exact_tent_model(k)
        exact_prediction = exact.predict(grid_x)
        np.testing.assert_allclose(exact_prediction, grid_y, rtol=0, atol=1e-12)
        arrays.update({f"k{k}_train_y": train_y, f"k{k}_validation_y": val_y,
                       f"k{k}_grid_y": grid_y, f"k{k}_constructed": exact_prediction})

        def validation_rmse(model):
            return float(np.sqrt(2 * model._data_loss(val_x, val_y)))

        fitted = {}
        for name, hidden_sizes in (("deep", (2,) * k), ("shallow", (2 * k,))):
            per_seed = []
            for seed in SEEDS:
                model = build_model(hidden_sizes, seed)
                assert model.n_parameters() == exact.n_parameters() == 6 * k + 1
                history = train_fixed_budget(model, train_x, train_y, batches[seed],
                                             CHECKPOINTS, validation_rmse)
                arrays[f"k{k}_{name}_seed{seed}"] = model.predict(grid_x)
                per_seed.append({"seed": seed, "validation_rmse": history,
                                 "final_validation_rmse": history[-1]})
            fitted[name] = {"hidden_sizes": hidden_sizes, "per_seed": per_seed,
                            "final_rmse_mean_sd": summarise(per_seed)["final_validation_rmse"]}

        runs.append({"compositions": k, "parameters_per_model": exact.n_parameters(),
                     "target_linear_pieces": 2**k, "shallow_linear_piece_upper_bound": 2 * k + 1,
                     "constructed_validation_rmse": validation_rmse(exact),
                     "constructed_grid_max_abs_error": float(np.max(np.abs(exact_prediction - grid_y))),
                     "constant_validation_rmse": float(np.sqrt(np.mean((val_y - train_y.mean())**2))),
                     **fitted})
        deep, shallow = (fitted[name]["final_rmse_mean_sd"][0] for name in ("deep", "shallow"))
        print(f"E3 k={k}: {exact.n_parameters()} parameters each, fitted RMSE {deep:.5f} / {shallow:.5f}",
              flush=True)

    measurements = {
        "settings": {"target": "t(x) = 2 min(x, 1-x) composed k times on [0, 1]",
                     "train_points": N_SAMPLES, "validation_points": N_SAMPLES, "grid_points": PLOT_POINTS,
                     "train_grid_offset": 0.25, "validation_grid_offset": 0.75,
                     "seeds": SEEDS, "batch_seed_salt": BATCH_SEED_SALT, "numpy_version": np.__version__,
                     "activation": "relu", "initialization": "he normal, zero biases",
                     "dtype": "float64", "optimizer": "adam", "adam_betas": [0.9, 0.999],
                     "adam_epsilon": 1e-8, "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE,
                     "update_budget": CHECKPOINTS[-1], "checkpoints": CHECKPOINTS, "dropout": 0.0,
                     "weight_decay": 0.0, "early_stopping": False,
                     "display_compositions": DISPLAY_DEPTH, "display_seed": 0},
        "runs": runs,
    }
    output_dir = save_measurements("e3", measurements)
    np.savez_compressed(output_dir / "tent_map_data.npz", **arrays)
    plot_depth_study(measurements, arrays, output_dir)
