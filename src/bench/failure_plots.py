"""Figures for the validation-set failure analysis."""

import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle


def plot_fashion_confusion(results, names, seed, run, output):
    fig = Figure(figsize=(12.6, 6.1), layout="constrained")
    axes = fig.subplots(1, 2)
    matrices = [np.array(results["confusion_matrices"][name][run]) for name in ("logistic", "mlp")]
    scale = PowerNorm(gamma=0.6, vmin=0, vmax=max(m.max() for m in matrices))
    ticks = np.arange(len(names))
    first, second = results["pair"]
    for ax, title, matrix in zip(axes, ("Logistic Regression", "NumPy MLP"), matrices, strict=True):
        heatmap = ax.imshow(matrix, cmap="Blues", norm=scale)
        ax.set(title=title, xlabel="Predicted class", ylabel="True class")
        ax.set_xticks(ticks, names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(ticks, names, fontsize=8)
        for row, col in np.ndindex(matrix.shape):
            value = matrix[row, col]
            color = "white" if scale(value) > 0.65 else "#162A39"
            ax.text(col, row, str(value), ha="center", va="center", color=color, fontsize=8)
        for row, col in ((first, second), (second, first)):
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, ec="#B84619", lw=2.0))
    fig.colorbar(heatmap, ax=axes, shrink=0.78, label="Validation images")
    fig.suptitle(f"Fashion-MNIST validation confusion matrices · seed {seed}\n"
                 f"Outlined cells show {names[first]} ↔ {names[second]}")
    fig.savefig(output / "fashion_validation_confusion.png", dpi=220)


def plot_fashion_examples(results, images, names, seed, example_count, output):
    fig = Figure(figsize=(11.4, 6.4), layout="constrained")
    panels = fig.subfigures(2, 2, wspace=0.06, hspace=0.07)
    for panel, group in zip(panels.flat, results["displayed_example_groups"], strict=True):
        outcome = group["outcome"]
        panel.suptitle(f"True {names[group['class_id']]} · MLP {outcome} ({group['count']})", fontsize=12,
                       color="#166B9C" if outcome == "corrected" else "#A9511D")
        axes = panel.subplots(1, example_count)
        for ax in axes:
            ax.set_axis_off()
        for ax, example in zip(axes, group["examples"]):
            row = example["validation_row"]
            ax.imshow(images[row].reshape(28, 28), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            lr, mlp = (names[example[f"{name}_prediction"]] for name in ("logistic", "mlp"))
            ax.set_title(f"Logistic {lr}\nMLP {mlp}", fontsize=8.5, pad=4)
        if not group["examples"]:
            axes[0].text(0.5, 0.5, "No examples", ha="center", va="center")
    fig.suptitle(f"Fashion-MNIST validation errors changed by the MLP · seed {seed}", fontsize=15)
    fig.savefig(output / "fashion_changed_errors.png", dpi=220)


def plot_adult_errors(results, seed, run, output):
    fig = Figure(figsize=(10.9, 4.1), layout="constrained")
    axes = fig.subplots(1, 3, width_ratios=(1, 1, 1.3))
    names = results["class_names"]
    styles = (("logistic", "Logistic Regression", "#A9511D"), ("mlp", "NumPy MLP", "#166B9C"))
    positions = np.arange(2)
    for index, (method, title, color) in enumerate(styles):
        ax = axes[index]
        matrix = np.asarray(results["confusion_matrices"][method][run])
        rate = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rate, vmin=0, vmax=1, cmap="Blues")
        for row, col in np.ndindex(matrix.shape):
            ax.text(col, row, f"{matrix[row, col]:,}\n{rate[row, col]:.1%}", ha="center", va="center",
                    color="white" if rate[row, col] > 0.64 else "#162A39", fontsize=10)
        ax.set(title=title, xlabel="Predicted income")
        ax.set_xticks(positions, names)
        ax.set_yticks(positions, names)

        summary = results["error_rates"][method]["mean_sd"]
        mean, sd = 100 * np.array([summary["false_positive_rate"], summary["false_negative_rate"]]).T
        axes[2].errorbar(positions + (-0.09, 0.09)[index], mean, yerr=sd, color=color,
                         marker="o", ls="none", ms=5, capsize=4, label=title)
    axes[0].set_ylabel("Observed income")
    axes[2].set(title="Error rates across five seeds", ylabel="Mean ± 1 sample SD (%)",
                xlim=(-0.4, 1.4), ylim=(0, None))
    axes[2].set_xticks(positions, ("False positives", "False negatives"))
    axes[2].grid(axis="y", alpha=0.22)
    axes[2].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle(f"Adult Census Income validation errors · 0.5 decision threshold\n"
                 f"Confusion matrices use seed {seed} and show percentages within each observed class.")
    fig.savefig(output / "adult_validation_errors.png", dpi=220)


def plot_housing_residuals(results, arrays, seed, run, output):
    fig = Figure(figsize=(10.5, 7.2), layout="constrained")
    residual_ax, rmse_ax = fig.subplots(2, 1, sharex=True, height_ratios=(3, 2))
    bands = results["bands"]
    positions = np.arange(len(bands))
    styles = (("mlp", "NumPy MLP", "#166B9C", -0.16), ("hgb", "Histogram Gradient Boosting", "#A9511D", 0.16))
    legend = []
    for method, title, color, shift in styles:
        raw = arrays[f"{method}_residual_kusd"][run]
        groups = [raw[arrays["price_band"] == index] for index in positions]
        residual_ax.boxplot(groups, positions=positions + shift, widths=0.27, patch_artist=True,
                           showfliers=False, whis=(10, 90), manage_ticks=False,
                           boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.45},
                           medianprops={"color": "#172B38", "linewidth": 1.5},
                           whiskerprops={"color": color}, capprops={"color": color})
        mean, sd = np.array([band["mean_sd"][method]["rmse_kusd"] for band in bands]).T
        rmse_ax.errorbar(positions + shift, mean, yerr=sd, color=color, marker="o", ms=4,
                         ls="none", capsize=4)
        legend.append(Patch(facecolor=color, alpha=0.55, label=title))
    residual_ax.set(title=f"Residual distributions · seed {seed} · whiskers show the 10th–90th percentiles",
                    ylabel="Prediction − observed (USD thousands)")
    residual_ax.axhline(0, color="#52616C", lw=1, ls="--", zorder=0)
    residual_ax.legend(handles=legend, frameon=False, loc="best", fontsize=9)
    rmse_ax.set(title="RMSE across five seeds · mean ± 1 sample SD", ylabel="RMSE (USD thousands)",
                xlabel="Observed home value band (USD thousands)")
    rmse_ax.set_xticks(positions, [f"{band['label']}\nn={band['n']:,}" for band in bands])
    for ax in (residual_ax, rmse_ax):
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("California Housing validation residuals by observed price band", fontsize=15)
    fig.savefig(output / "housing_residuals_by_price_band.png", dpi=220)
