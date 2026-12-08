"""Analyse paired validation predictions on all three benchmark datasets."""

import json

import numpy as np
from sklearn import __version__ as sklearn_version

from baselines.hist_gradient_boosting import hist_gradient_boosting
from baselines.logistic import logistic
from bench.data.adult import load_adult
from bench.data.fmnist import load_fmnist_train_val
from bench.data.housing import load_housing
from bench.failure_plots import (
    plot_adult_errors, plot_fashion_confusion, plot_fashion_examples, plot_housing_residuals,
)
from bench.fixed_budget import SEEDS
from bench.metrics import confusion_matrix
from bench.results import RESULTS_DIR, save_measurements, summarise
from mlp.model import MLP

SPLIT_SEED = 4330
DISPLAY_SEED = 0
EXAMPLES_PER_GROUP = 3
GARMENTS = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker",
            "Bag", "Ankle boot")
INCOME_LABELS = ("≤$50k", ">$50k")
PRICE_CUTS_KUSD = (100, 200, 300, 400, 500)
PRICE_LABELS = ("<100", "100–<200", "200–<300", "300–<400", "400–<500", "≥500")


def benchmark_settings(dataset, name):
    """Read the selected configuration and fixed settings saved with the benchmark."""
    path = RESULTS_DIR / f"{dataset}_{name}.json"
    hyperparameters = json.loads(path.read_text(encoding="utf-8"))["hyperparameters"]
    return {key: value for key, value in hyperparameters.items() if key != "tuning"}


def fit_validation_models(data, settings, dataset):
    X_train, y_train, X_val, y_val = data
    selected = settings["mlp"]["selected"]
    fixed = {key: value for key, value in settings["mlp"].items() if key != "selected"}
    regression = dataset == "housing"
    baseline_name = "hgb" if regression else "logistic"
    task = "regression" if regression else "classification"
    dtype = np.float32 if dataset == "fmnist" else np.float64
    baseline_settings = settings[baseline_name]["selected"]
    predictions = {"mlp": [], baseline_name: []}
    mlp_epochs = []
    for seed in SEEDS:
        baseline = (hist_gradient_boosting(task, random_state=seed, **baseline_settings) if regression else
                    logistic(random_state=seed, **baseline_settings))
        baseline.fit(X_train, y_train)
        mlp = MLP(hidden_sizes=(selected["width"],) * 2, lr=selected["lr"], seed=seed,
                  task=task, dtype=dtype, **fixed).fit(X_train, y_train, X_val, y_val)
        predictions[baseline_name].append(baseline.predict(X_val))
        predictions["mlp"].append(mlp.predict(X_val))
        mlp_epochs.append(len(mlp.history_["val"]))
        print(f"E6 {dataset}, seed {seed}: predicted {len(y_val)} validation rows", flush=True)
    return {name: np.stack(values) for name, values in predictions.items()}, mlp_epochs


def most_confused_pair(matrix):
    """Maximize the baseline's two directed confusions, breaking ties by class IDs."""
    first, second = np.triu_indices(len(matrix), k=1)
    ranking = matrix[first, second] + matrix[second, first]
    index = int(np.argmax(ranking))
    return int(first[index]), int(second[index])


def error_transitions(y, logistic_pred, mlp_pred, class_id, other_id=None):
    true_class = y == class_id
    logistic_correct = logistic_pred == y
    mlp_correct = mlp_pred == y
    corrected = true_class & ~logistic_correct & mlp_correct
    introduced = true_class & logistic_correct & ~mlp_correct
    counts = {"support": int(true_class.sum()),
              "logistic_errors": int((true_class & ~logistic_correct).sum()),
              "mlp_errors": int((true_class & ~mlp_correct).sum()),
              "corrected": int(corrected.sum()), "introduced": int(introduced.sum())}
    if other_id is not None:
        counts["corrected_from_other_class"] = int((corrected & (logistic_pred == other_id)).sum())
        counts["introduced_to_other_class"] = int((introduced & (mlp_pred == other_id)).sum())
    assert counts["logistic_errors"] - counts["corrected"] + counts["introduced"] == counts["mlp_errors"]
    return counts, {"corrected": np.flatnonzero(corrected), "introduced": np.flatnonzero(introduced)}


def validation_confusions(y, predictions, n_classes):
    return {name: np.stack([confusion_matrix(y, pred, n_classes) for pred in values])
            for name, values in predictions.items()}


def fashion_analysis(data):
    settings = {name: benchmark_settings("fmnist", name) for name in ("logistic", "mlp")}
    predictions, epochs = fit_validation_models(data, settings, "fmnist")
    _, y_train, X_val, y = data
    display_run = SEEDS.index(DISPLAY_SEED)
    logistic_pred, mlp_pred = (predictions[name][display_run] for name in ("logistic", "mlp"))
    matrices = validation_confusions(y, predictions, len(GARMENTS))
    baseline_matrix = matrices["logistic"][display_run]
    pair = most_confused_pair(baseline_matrix)
    groups = []
    counts_by_class = []
    for class_id, other_id in (pair, pair[::-1]):
        per_seed = []
        for index, seed in enumerate(SEEDS):
            counts, rows = error_transitions(y, predictions["logistic"][index], predictions["mlp"][index],
                                             class_id, other_id)
            per_seed.append({"seed": seed, **counts})
            if seed == DISPLAY_SEED:
                for outcome, candidates in rows.items():
                    examples = [{"validation_row": int(row), "logistic_prediction": int(logistic_pred[row]),
                                 "mlp_prediction": int(mlp_pred[row])} for row in candidates[:EXAMPLES_PER_GROUP]]
                    groups.append({"class_id": class_id, "outcome": outcome, "count": counts[outcome],
                                   "examples": examples})
        bounds = summarise([{key: run[key] for key in ("logistic_errors", "mlp_errors", "corrected", "introduced")}
                            for run in per_seed])
        counts_by_class.append({"class_id": class_id, "class_name": GARMENTS[class_id],
                                "per_seed": per_seed, "mean_sd": bounds})
    first, second = pair
    results = {"training_examples": len(y_train), "validation_examples": len(y), "class_names": GARMENTS,
               "settings": {**settings, "mlp_dtype": "float32", "mlp_epochs_by_seed": epochs},
               "pair_selection": "largest off-diagonal sum of both directions in the seed-0 logistic validation matrix; ties by class ID",
               "pair": pair, "logistic_pair_confusions": [int(baseline_matrix[first, second]),
                                                           int(baseline_matrix[second, first])],
               "mlp_pair_confusions": [int(matrices["mlp"][display_run, first, second]),
                                      int(matrices["mlp"][display_run, second, first])],
               "confusion_matrices": {name: array.tolist() for name, array in matrices.items()},
               "counts_by_class": counts_by_class, "displayed_example_groups": groups}
    arrays = {"true_label": y, **predictions}
    return results, arrays, X_val


def adult_analysis(data):
    settings = {name: benchmark_settings("adult", name) for name in ("logistic", "mlp")}
    predictions, epochs = fit_validation_models(data, settings, "adult")
    y = data[3]
    matrices = validation_confusions(y, predictions, len(INCOME_LABELS))
    counts_by_class = []
    for class_id, class_name in enumerate(INCOME_LABELS):
        per_seed = []
        for index, seed in enumerate(SEEDS):
            counts, _ = error_transitions(y, predictions["logistic"][index], predictions["mlp"][index], class_id)
            per_seed.append({"seed": seed, **counts})
        counts_by_class.append({"class_id": class_id, "class_name": class_name, "per_seed": per_seed})

    rates_by_method = {}
    for method, by_seed in matrices.items():
        error_rates = [{"false_positive_rate": float(matrix[0, 1] / matrix[0].sum()),
                        "false_negative_rate": float(matrix[1, 0] / matrix[1].sum())} for matrix in by_seed]
        rates_by_method[method] = {"per_seed": [{"seed": seed, **row}
                                              for seed, row in zip(SEEDS, error_rates, strict=True)],
                                   "mean_sd": summarise(error_rates)}
    results = {"training_examples": len(data[1]), "validation_examples": len(y), "class_names": INCOME_LABELS,
               "settings": {**settings, "mlp_dtype": "float64", "mlp_epochs_by_seed": epochs,
                            "threshold": 0.5, "threshold_ties": "label 0"},
               "confusion_matrices": {name: array.tolist() for name, array in matrices.items()},
               "counts_by_class": counts_by_class, "error_rates": rates_by_method}
    return results, {"true_label": y, **predictions}


def residual_metrics(residuals):
    return {"mean_residual_kusd": float(residuals.mean()), "mae_kusd": float(np.abs(residuals).mean()),
            "rmse_kusd": float(np.sqrt(np.square(residuals).mean()))}


def housing_analysis(data):
    settings = {name: benchmark_settings("housing", name) for name in ("hgb", "mlp")}
    predictions, epochs = fit_validation_models(data, settings, "housing")
    observed = data[3] * 100  # The loader uses units of $100,000. E6 reports dollars in thousands.
    residuals = {name: values * 100 - observed for name, values in predictions.items()}
    band_ids = np.searchsorted(PRICE_CUTS_KUSD, observed, side="right")
    bands = []
    overall = {name: summarise([residual_metrics(values) for values in array])
               for name, array in residuals.items()}
    for band_id, label in enumerate(PRICE_LABELS):
        mask = band_ids == band_id
        n = int(mask.sum())
        per_seed = []
        for index, seed in enumerate(SEEDS):
            mlp, hgb = (residuals[name][index, mask] for name in ("mlp", "hgb"))
            per_seed.append({"seed": seed, "mlp": residual_metrics(mlp), "hgb": residual_metrics(hgb),
                             "mse_gap_contribution_kusd_squared": float((np.square(mlp).sum() -
                                                                         np.square(hgb).sum()) / len(observed))})
        bands.append({"label": label, "n": n, "per_seed": per_seed,
                      "mean_sd": {name: summarise([row[name] for row in per_seed]) for name in residuals},
                      "mean_mse_gap_contribution_kusd_squared": float(np.mean([
                          row["mse_gap_contribution_kusd_squared"] for row in per_seed]))})
    results = {"training_examples": len(data[1]), "validation_examples": len(observed),
               "settings": {**settings, "mlp_dtype": "float64", "mlp_epochs_by_seed": epochs},
               "residual_definition": "prediction minus observed price, in thousands of dollars",
               "observed_price_cuts_kusd": PRICE_CUTS_KUSD,
               "gap_contribution_definition": "(MLP squared error sum minus HGB squared error sum) in the band, divided by total validation rows",
               "overall_mean_sd": overall, "bands": bands}
    arrays = {"observed_kusd": observed, "price_band": band_ids,
              **{f"{name}_residual_kusd": array for name, array in residuals.items()}}
    return results, arrays


def main():
    fashion, fashion_arrays, images = fashion_analysis(load_fmnist_train_val(SPLIT_SEED))
    adult, adult_arrays = adult_analysis(load_adult(SPLIT_SEED)[:4])
    housing, housing_arrays = housing_analysis(load_housing(SPLIT_SEED)[:4])
    measurements = {"settings": {"split": "validation", "split_seed": SPLIT_SEED, "seeds": SEEDS,
                                  "display_seed": DISPLAY_SEED, "numpy_version": np.__version__,
                                  "scikit_learn_version": sklearn_version,
                                  "example_rule": "first three matching validation row positions per group"},
                    "fashion_mnist": fashion, "adult_census_income": adult, "california_housing": housing}
    output = save_measurements("e6", measurements)
    np.savez_compressed(output / "fashion_validation_predictions.npz", **fashion_arrays)
    np.savez_compressed(output / "adult_validation_predictions.npz", **adult_arrays)
    np.savez_compressed(output / "housing_validation_residuals.npz", **housing_arrays)
    display_run = SEEDS.index(DISPLAY_SEED)
    plot_fashion_confusion(fashion, GARMENTS, DISPLAY_SEED, display_run, output)
    plot_fashion_examples(fashion, images, GARMENTS, DISPLAY_SEED, EXAMPLES_PER_GROUP, output)
    plot_adult_errors(adult, DISPLAY_SEED, display_run, output)
    plot_housing_residuals(housing, housing_arrays, DISPLAY_SEED, display_run, output)
    print(f"Wrote E6 measurements and figures to {output}")
