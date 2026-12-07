"""Figures for the report.

Figures implied by the approval:
- confusion matrix (Fashion-MNIST)
- per-layer activation and gradient-norm measurements (initialisation / gradient-flow experiment)
- depth-separation results (tent maps)
"""

import numpy as np
from matplotlib.figure import Figure


def plot_initialization_study(results, output_dir):
    """Save E2's initialization diagnostics and paired validation curves."""
    runs = results["runs"]
    settings = results["settings"]
    methods = {"he": ("He normal", "#166B9C", "-"),
               "xavier": ("Xavier normal", "#A9511D", "--")}
    layers = [f"H{i}" for i in range(1, len(settings["hidden_sizes"]) + 1)] + ["Out"]
    panels = (
        ("activation_second_moment", "Activation second moment", ["Input", *layers]),
        ("weight_gradient_rms", "Weight gradient RMS", layers),
        ("bias_gradient_rms", "Bias gradient RMS", layers),
    )

    fig = Figure(figsize=(11.5, 4), layout="constrained")
    axes = fig.subplots(1, len(panels))
    for ax, (metric, title, labels) in zip(axes, panels, strict=True):
        positions = np.arange(len(labels))
        for method, (name, color, style) in methods.items():
            values = np.array([run[method][metric] for run in runs])
            ax.plot(positions, values.T, color=color, alpha=0.17, lw=0.8, ls=style)
            ax.plot(positions, values.mean(axis=0), color=color, lw=2, ls=style,
                    marker="o", ms=3, label=name)
        ax.set(title=title, yscale="log", xlabel="Layer")
        ax.set_xticks(positions, labels)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower left", frameon=False, fontsize=9)
    fig.suptitle("Fashion-MNIST gradient flow before training\n"
                 "Thin lines show individual seeds. Bold lines show their mean.")
    fig.savefig(output_dir / "gradient_flow.png", dpi=240)

    fig = Figure(figsize=(8.2, 6.1), layout="constrained")
    loss_ax, diff_ax = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
    updates = settings["checkpoints"]
    curves = {}
    for method, (name, color, style) in methods.items():
        curves[method] = np.array([run[method]["validation_loss"] for run in runs])
        mean, sd = curves[method].mean(axis=0), curves[method].std(axis=0, ddof=1)
        loss_ax.fill_between(updates, mean - sd, mean + sd, color=color, alpha=0.16, lw=0)
        loss_ax.plot(updates, mean, color=color, lw=2, ls=style, marker="o", ms=3, label=name)
    loss_ax.set_ylabel("Mean cross-entropy")
    loss_ax.legend(frameon=False, title="Mean ± 1 sample SD")

    differences = curves["xavier"] - curves["he"]
    diff_ax.axhline(0, color="#727B84", ls="--", lw=0.9)
    diff_ax.plot(updates, differences.T, color="#514873", alpha=0.22, lw=0.9)
    diff_ax.plot(updates, differences.mean(axis=0), color="#514873", lw=2,
                 marker="o", ms=3, label="Mean of paired differences")
    diff_ax.set(xlabel="Optimizer updates", ylabel="Xavier − He loss")
    diff_ax.margins(x=0.015)
    diff_ax.legend(frameon=False, loc="lower right")
    for ax in (loss_ax, diff_ax):
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(f"Fashion-MNIST validation loss across {len(runs)} paired seeds")
    fig.savefig(output_dir / "validation_loss.png", dpi=240)


def plot_depth_study(results, arrays, output_dir):
    settings = results["settings"]
    runs = results["runs"]
    k, seed = settings["display_compositions"], settings["display_seed"]
    x = arrays["grid_x"]
    fig = Figure(figsize=(10.8, 4.6), layout="constrained")
    fit_ax, rmse_ax = fig.subplots(1, 2)
    fit_ax.plot(x, arrays[f"k{k}_grid_y"], color="#3D4650", alpha=0.40, lw=2.8, label="Target")
    fit_ax.plot(x, arrays[f"k{k}_constructed"], color="#303841", ls=":", lw=1.5, label="Constructed deep")
    compositions = [run["compositions"] for run in runs]
    for method, name, color, style in (("deep", "Fitted deep", "#166B9C", "-"),
                                       ("shallow", "Fitted shallow", "#A9511D", "--")):
        fit_ax.plot(x, arrays[f"k{k}_{method}_seed{seed}"], color=color, ls=style, lw=1.7, label=name)
        mean, sd = np.array([run[method]["final_rmse_mean_sd"] for run in runs]).T
        rmse_ax.errorbar(compositions, mean, yerr=sd, color=color, ls=style, lw=1.7,
                         marker="o", ms=4, capsize=3, label=name)
    rmse_ax.plot(compositions, [run["constructed_validation_rmse"] for run in runs], color="#303841",
                 ls=":", marker="x", ms=5, label="Constructed deep")
    rmse_ax.plot(compositions, [run["constant_validation_rmse"] for run in runs], color="#716B80",
                 ls="-.", lw=1.2, zorder=1, label="Training-mean predictor")
    rmse_ax.set_xticks(compositions, [f"{run['compositions']}\n{run['parameters_per_model']} params"
                                     for run in runs])
    fit_ax.set(title=f"Fits at k = {k}, training seed {seed}", xlabel="Input x", ylabel="Output")
    rmse_ax.set(title="Validation RMSE across five seeds", xlabel="Compositions k", ylabel="RMSE")
    for ax in (fit_ax, rmse_ax):
        ax.grid(axis="y", alpha=0.25)
    fit_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2, frameon=False, fontsize=8)
    rmse_ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Composed tent maps with a matched parameter count")
    fig.savefig(output_dir / "depth_separation.png", dpi=240)


def plot_optimizer_study(results, output_dir):
    updates = results["settings"]["checkpoints"]
    rates = sorted({run["learning_rate"] for run in results["runs"]})
    styles = {"sgd": ("SGD", "#166B9C", "-"), "momentum": ("Momentum", "#A9511D", "--"),
              "adam": ("Adam", "#317450", "-.")}
    fig = Figure(figsize=(10.9, 3.8), layout="constrained")
    axes = fig.subplots(1, len(rates), sharex=True, sharey=True)
    for ax, lr in zip(axes, rates, strict=True):
        for run in results["runs"]:
            if run["learning_rate"] != lr:
                continue
            name, color, style = styles[run["optimizer"]]
            losses = np.array([[point["cross_entropy"] for point in seed["validation_metrics"]]
                               for seed in run["per_seed"]])
            mean, sd = losses.mean(axis=0), losses.std(axis=0, ddof=1)
            ax.fill_between(updates, mean - sd, mean + sd, color=color, alpha=0.13, lw=0)
            ax.plot(updates, mean, color=color, ls=style, lw=1.8, marker="o", ms=3, label=name)
        ax.set(title=f"Learning rate {lr:g}", xlabel="Optimizer updates")
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Validation cross-entropy")
    axes[-1].legend(frameon=False, title="Mean ± 1 sample SD", fontsize=8)
    fig.suptitle("Fashion-MNIST optimizer comparison across five paired seeds")
    fig.savefig(output_dir / "optimizer_comparison.png", dpi=240)


def plot_sensitivity_study(results, output_dir):
    runs = results["runs"]
    widths = sorted({run["width"] for run in runs})
    rates = sorted({run["learning_rate"] for run in runs})
    fig = Figure(figsize=(8.4, 3.8), layout="constrained")
    axes = fig.subplots(1, 2)
    metrics = (("cross_entropy", "Validation cross-entropy", 1), ("accuracy", "Validation accuracy (%)", 100))
    for ax, (metric, label, scale) in zip(axes, metrics, strict=True):
        for width, color, style in zip(widths, ("#166B9C", "#A9511D"), ("-", "--"), strict=True):
            by_rate = {run["learning_rate"]: run["final_mean_sd"][metric]
                       for run in runs if run["width"] == width}
            mean, sd = scale * np.array([by_rate[lr] for lr in rates]).T
            ax.errorbar(rates, mean, yerr=sd, color=color, ls=style, marker="o", ms=4, capsize=4,
                        label=f"Width {width}")
        ax.set(xlabel="Adam learning rate", ylabel=label, xscale="log")
        ax.set_xticks(rates, [f"{rate:g}" for rate in rates])
        ax.minorticks_off()
        ax.set_xlim(rates[0] / 1.4, rates[-1] * 1.4)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, title="Mean ± 1 sample SD", fontsize=8)
    fig.suptitle(f"Fashion-MNIST hyperparameter sensitivity after {results['settings']['update_budget']} updates")
    fig.savefig(output_dir / "hyperparameter_sensitivity.png", dpi=240)
