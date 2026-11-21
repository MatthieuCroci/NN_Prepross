"""Plot saved training/validation results without recomputing predictions.

Run from the project directory with ``python -m warmstart.plot_training``.
Only finished-run summaries, seed histories, and the selected seed's validation
prediction archive are read. Figures are saved separately from run artifacts.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PROJECT_ROOT / "runs" / "shared_ry_mlp_n3_v1"


def _read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _history_arrays(path):
    history = _read_json(path)
    if not isinstance(history, list) or not history:
        raise ValueError("Missing or empty training history: " + str(path))
    arrays = {
        "epoch": np.array([row["epoch"] for row in history], dtype=float),
        "training_loss": np.array([row["training_angles"]["circular_loss"]
                                   for row in history], dtype=float),
        "validation_loss": np.array([row["validation_angles"]["circular_loss"]
                                     for row in history], dtype=float),
        "validation_ratio": np.array([row["validation_time"]["mean_ratio"]
                                      for row in history], dtype=float),
    }
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite metrics in history: " + str(path))
    if (np.diff(arrays["epoch"]) <= 0).any() or (arrays["epoch"] < 0).any():
        raise ValueError("Epochs must be nonnegative and strictly increasing")
    if any((arrays[name] < 0).any() for name in
           ("training_loss", "validation_loss", "validation_ratio")):
        raise ValueError("Losses and time ratios must be nonnegative")
    return arrays


def plot_training(run=DEFAULT_RUN, output=None):
    """Create training_curves.png/.pdf from an already completed training run."""
    run = Path(run).resolve()
    summary = _read_json(run / "summary.json")
    manifest = _read_json(run / "manifest.json")
    required_status = "trained_validation_selected_test_pending"
    if summary.get("status") != required_status or manifest.get("status") != required_status:
        raise ValueError("Plotting requires a finished, validation-selected training run")
    selected_seed = int(summary["selected_seed"])
    selected_epoch = int(summary["selected_epoch"])
    seed_numbers = [int(result["seed"]) for result in summary["seeds"]]
    if (not seed_numbers or len(set(seed_numbers)) != len(seed_numbers)
            or selected_seed not in seed_numbers):
        raise ValueError("Invalid seed list or selected seed in run summary")
    histories = {seed: _history_arrays(run / f"seed_{seed}" / "history.json")
                 for seed in seed_numbers}
    chosen = histories[selected_seed]
    selected_rows = np.flatnonzero(chosen["epoch"] == selected_epoch)
    if len(selected_rows) != 1:
        raise ValueError("Selected epoch is absent or ambiguous in selected seed history")
    selected_index = int(selected_rows[0])

    # This explicit validation path is the only prediction archive opened.
    prediction_path = run / f"seed_{selected_seed}" / "validation_predictions.npz"
    with np.load(prediction_path, allow_pickle=False) as predictions:
        teacher = np.asarray(predictions["theta_teacher"], dtype=float)
        predicted = np.asarray(predictions["theta_predicted"], dtype=float)
    if (teacher.ndim != 1 or predicted.shape != teacher.shape or not len(teacher)
            or not np.isfinite(teacher).all() or not np.isfinite(predicted).all()):
        raise ValueError("Validation angle arrays must be matching, finite, nonempty vectors")
    teacher_plot = (teacher + np.pi) % (2 * np.pi) - np.pi
    angular_error = np.arctan2(np.sin(predicted - teacher), np.cos(predicted - teacher))
    predicted_plot = teacher_plot + angular_error

    output = (PROJECT_ROOT / "results" / run.name if output is None else Path(output)).resolve()
    if output == run or run in output.parents:
        raise ValueError("Figures must be outside the frozen training-run directory")
    output.mkdir(parents=True, exist_ok=True)
    png_path, pdf_path = output / "training_curves.png", output / "training_curves.pdf"

    style = {
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 8.5, "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    }
    colors = ["#1768AC", "#D47822", "#26866A", "#8C5FA8", "#B94D67"]
    loss_floor = 1e-16
    zeros_present = any((history["training_loss"] == 0).any()
                        or (history["validation_loss"] == 0).any()
                        for history in histories.values())
    with plt.rc_context(style):
        figure, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
        first, second, third = axes
        for index, seed in enumerate(seed_numbers):
            color, history = colors[index % len(colors)], histories[seed]
            first.plot(history["epoch"], np.maximum(history["training_loss"], loss_floor),
                       color=color, linewidth=1.7, label=f"Seed {seed}")
            first.plot(history["epoch"], np.maximum(history["validation_loss"], loss_floor),
                       color=color, linewidth=1.5, linestyle="--", alpha=0.85)
            second.plot(history["epoch"], history["validation_ratio"], color=color,
                        linewidth=1.7, label=f"Seed {seed}")
        first.set_yscale("log")
        first.set_title("(a) Circular loss")
        first.set_xlabel("Epoch")
        first.set_ylabel(r"Mean $1-\cos(\hat\theta-\theta^*)$ (dimensionless)")
        seed_legend = first.legend(loc="upper right", title="Initialization", frameon=False)
        first.add_artist(seed_legend)
        first.legend(handles=[Line2D([0], [0], color="#333333", label="Training", linewidth=1.7),
                              Line2D([0], [0], color="#333333", label="Validation",
                                     linestyle="--", linewidth=1.5)],
                     loc="lower left", frameon=False)

        second.axhline(1.0, color="#555555", linestyle="--", linewidth=1.1,
                       label="Teacher reference = 1")
        second.axvline(selected_epoch, color="#777777", linestyle=":", linewidth=0.9)
        selected_color = colors[seed_numbers.index(selected_seed) % len(colors)]
        second.scatter([selected_epoch], [chosen["validation_ratio"][selected_index]],
                       s=65, facecolor=selected_color, edgecolor="white", linewidth=1.0, zorder=5)
        second.set_title("(b) Validation relaxation time")
        second.set_xlabel("Epoch")
        second.set_ylabel(r"Mean $t_\epsilon(\hat\theta) / t_\epsilon(\theta^*)$")
        second.legend(loc="upper right", frameon=False)

        third.scatter(teacher_plot, predicted_plot, s=30, color=selected_color,
                      edgecolor="white", linewidth=0.45, alpha=0.85, zorder=3)
        lower = float(min(teacher_plot.min(), predicted_plot.min()))
        upper = float(max(teacher_plot.max(), predicted_plot.max()))
        padding = max(0.03, 0.08 * (upper - lower))
        limits = (lower - padding, upper + padding)
        third.plot(limits, limits, color="#555555", linestyle="--", linewidth=1.1,
                   label="Identity")
        third.set_xlim(limits)
        third.set_ylim(limits)
        third.set_aspect("equal", adjustable="box")
        third.set_title("(c) Selected model — validation only")
        third.set_xlabel(r"Teacher angle $\theta^*$ (rad)")
        third.set_ylabel(r"Predicted angle $\hat\theta$ (rad)")
        third.legend(loc="upper left", frameon=False)
        third.text(0.97, 0.03, f"{len(teacher)} validation instances\n"
                   f"Circular MAE = {np.mean(np.abs(angular_error)):.4f} rad",
                   transform=third.transAxes, ha="right", va="bottom", fontsize=8.5)
        for axis in axes:
            axis.grid(True, color="#D8DDE3", linewidth=0.65, alpha=0.7)
            axis.set_axisbelow(True)
        figure.suptitle("Shared-Ry network: training and validation", fontsize=15, y=0.985)
        footer = (f"Selected by validation mean time ratio: seed {selected_seed}, epoch {selected_epoch}. "
                  "Final-test performance is not displayed.\n"
                  "Predicted angles are shifted by multiples of 2π to the nearest teacher representative.")
        if zeros_present:
            footer += " Zero losses are shown at 10⁻¹⁶ on the log axis."
        figure.text(0.5, 0.025, footer, ha="center", va="bottom", fontsize=9, color="#444444")
        figure.tight_layout(rect=(0, 0.115, 1, 0.94), w_pad=2.8)
        figure.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white",
                       metadata={"Title": "Shared-Ry network: training and validation",
                                 "Subject": "Saved training and validation metrics; no final-test evaluation"})
        plt.close(figure)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN,
                        help="Finished training run (default: runs/shared_ry_mlp_n3_v1)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Separate output directory (default: results/<run-name>)")
    arguments = parser.parse_args()
    paths = plot_training(arguments.run, arguments.output)
    print(json.dumps(paths, indent=2))


if __name__ == "__main__":
    main()
