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
