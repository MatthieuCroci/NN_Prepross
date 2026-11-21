"""Plot a completed edge/bulk training run using training/validation artifacts.

From the project root:
    python3 -m warmstart.edge_bulk.plot_training

Only the run's manifest, configuration, summary, per-seed histories, and the
selected seed's validation_predictions.npz are read. Dataset archives and
reserved-test predictions are never opened. This helper calls no simulator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
READY_STATUS = "trained_validation_selected_test_pending"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _summary(values: np.ndarray) -> dict:
    return {"count": int(len(values)), "mean": float(np.mean(values)),
            "median": float(np.median(values)), "p90": float(np.quantile(values, 0.9)),
            "min": float(np.min(values)), "max": float(np.max(values))}


def load_run(run_dir: Path) -> dict:
    """Read and check only the explicit training/validation artifact paths."""
    run_dir = Path(run_dir).resolve()
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Training run is not available yet: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != READY_STATUS:
        raise ValueError(f"Wait for completed training; current run status is {manifest.get('status')!r}")
    if manifest.get("test_evaluated") is not False:
        raise ValueError("Expected a training artifact manifest with test_evaluated=False")
    hashes = manifest.get("artifacts_sha256", {})
    used_hashes = {"manifest.json": _sha256(manifest_path)}

    def checked_path(name: str) -> Path:
        path = run_dir / name
        if name not in hashes or not path.is_file() or _sha256(path) != hashes[name]:
            raise ValueError(f"Missing or changed frozen run artifact: {name}")
        used_hashes[name] = hashes[name]
        return path

    config = json.loads(checked_path("config.json").read_text())
    summary = json.loads(checked_path("summary.json").read_text())
    if summary.get("status") != READY_STATUS or summary.get("test_evaluated") is not False:
        raise ValueError("Run summary must describe completed training with the test reserved")
    selected_seed = summary["selected_seed"]
    selected_epoch = summary["selected_epoch"]
    if type(selected_seed) is not int or type(selected_epoch) is not int or selected_epoch < 0:
        raise ValueError("Selected seed and epoch must be integer run metadata")
    histories = []
    seen_seeds = set()
    for result in summary["seeds"]:
        seed = result["seed"]
        if type(seed) is not int or seed < 0 or seed in seen_seeds:
            raise ValueError("Run seeds must be distinct nonnegative integers")
        seen_seeds.add(seed)
        history = json.loads(checked_path(f"seed_{seed}/history.json").read_text())
        if not history:
            raise ValueError(f"Empty history for seed {seed}")
        epochs = np.array([row["epoch"] for row in history])
        if epochs.dtype.kind not in "iu" or epochs[0] < 0 or np.any(np.diff(epochs) <= 0):
            raise ValueError(f"History epochs must increase strictly for seed {seed}")
        mean_ratio = np.array([row["validation_time"]["mean_ratio"] for row in history], dtype=float)
        train_loss = np.array([row["training_angles"]["circular_loss"] for row in history], dtype=float)
        val_loss = np.array([row["validation_angles"]["circular_loss"] for row in history], dtype=float)
        if (not np.isfinite(np.concatenate([mean_ratio, train_loss, val_loss])).all()
                or np.any(mean_ratio <= 0) or np.any(train_loss < 0) or np.any(val_loss < 0)):
            raise ValueError(f"Invalid time ratios or losses in seed {seed} history")
        histories.append({"seed": seed, "epochs": epochs, "mean_ratio": mean_ratio,
                          "train_loss": train_loss, "val_loss": val_loss})
    if selected_seed not in seen_seeds:
        raise ValueError("Selected seed is absent from the run histories")
    selected_history = next(item for item in histories if item["seed"] == selected_seed)
    if selected_epoch not in selected_history["epochs"]:
        raise ValueError("Selected epoch is absent from its seed history")
    prediction_path = checked_path(f"seed_{selected_seed}/validation_predictions.npz")
    required = {"id", "group_id", "features", "theta_predicted", "theta_teacher",
                "time_predicted", "time_teacher", "time_ratio"}
    with np.load(prediction_path, allow_pickle=False) as archive:
        if not required <= set(archive.files):
            raise ValueError("Selected validation predictions lack required arrays")
        arrays = {name: archive[name].copy() for name in required}
        if "shared_time" in archive.files:
            arrays["shared_time"] = archive["shared_time"].copy()
    count = len(arrays["time_teacher"])
    if count == 0 or count != manifest["validation_count"]:
        raise ValueError("Validation prediction count does not match the run manifest")
    shapes = {"features": (count, 3), "theta_predicted": (count, 2), "theta_teacher": (count, 2),
              "time_predicted": (count,), "time_teacher": (count,), "time_ratio": (count,)}
    if "shared_time" in arrays:
        shapes["shared_time"] = (count,)
    for name, shape in shapes.items():
        if (arrays[name].shape != shape or arrays[name].dtype.kind not in "fiu"
                or not np.isfinite(arrays[name]).all()):
            raise ValueError(f"Invalid validation array: {name}")
        if (name.startswith("time_") or name == "shared_time") and np.any(arrays[name] <= 0):
            raise ValueError(f"Validation {name} must be positive")
    for name in ("id", "group_id"):
        if arrays[name].shape != (count,) or arrays[name].dtype.kind not in "US":
            raise ValueError(f"Validation {name} must be a string vector")
    ratios = arrays["time_predicted"] / arrays["time_teacher"]
    if not np.allclose(ratios, arrays["time_ratio"], rtol=1e-12, atol=1e-12):
        raise ValueError("Stored validation ratios disagree with the stored times")
    if not np.isclose(np.mean(ratios), summary["selected_validation_time"]["mean_ratio"],
                      rtol=1e-12, atol=1e-12):
        raise ValueError("Selected validation predictions disagree with the run summary")
    return {"run_dir": run_dir, "manifest": manifest, "config": config, "summary": summary,
            "histories": histories, "predictions": arrays, "source_artifacts_sha256": used_hashes}


def render(run_dir: Path, output_dir: Path) -> dict[str, Path]:
    """Write the four-panel figure and a descriptive validation-only summary."""
    data = load_run(run_dir)
    config, summary, manifest = data["config"], data["summary"], data["manifest"]
    arrays = data["predictions"]
    selected_seed, selected_epoch = summary["selected_seed"], summary["selected_epoch"]
    teacher = (arrays["theta_teacher"] + np.pi) % (2 * np.pi) - np.pi
    difference = arrays["theta_predicted"] - arrays["theta_teacher"]
    error = np.arctan2(np.sin(difference), np.cos(difference))
    aligned_prediction = teacher + error
    ratio_summary = _summary(arrays["time_predicted"] / arrays["time_teacher"])
    angle_summary = {
        name: {"circular_loss": float(np.mean(2 * np.sin(error[:, column] / 2) ** 2)),
               "circular_mae_radians": float(np.mean(np.abs(error[:, column]))),
               "max_circular_error_radians": float(np.max(np.abs(error[:, column])))}
        for column, name in enumerate(("theta_edge", "theta_bulk"))}
    report = {
        "schema_version": 1, "run_directory": str(data["run_dir"]),
        "scope": "training histories and validation predictions only",
        "selection_caveat": "These validation instances selected the checkpoint; this is not held-out test performance.",
        "selected_seed": selected_seed, "selected_epoch": selected_epoch,
        "fit_count": manifest["fit_count"], "validation_count": manifest["validation_count"],
        "validation_field_groups": manifest["validation_field_groups"],
        "nn_time_over_two_angle_teacher_time": ratio_summary,
        "angle_agreement": angle_summary,
        "teacher_is_certified_optimum": False,
        "test_evaluated": False,
        "source_artifacts_sha256": data["source_artifacts_sha256"],
    }
    if "shared_time" in arrays:
        tolerance = 1e-6
        shared_ratio = arrays["time_predicted"] / arrays["shared_time"]
        faster = shared_ratio < 1 - tolerance
        slower = shared_ratio > 1 + tolerance
        tied = ~(faster | slower)
        report["shared_angle_comparison"] = {
            "nn_time_over_shared_teacher_time": _summary(shared_ratio),
            "shared_teacher_time_over_two_angle_teacher_time": _summary(
                arrays["shared_time"] / arrays["time_teacher"]),
            "shared_teacher_time_over_nn_time": _summary(
                arrays["shared_time"] / arrays["time_predicted"]),
            "relative_tolerance": tolerance,
            "classification_rule": "NN/shared < 1-tolerance is faster; > 1+tolerance is slower; otherwise tied.",
            "nn_faster_count": int(np.count_nonzero(faster)),
            "nn_slower_count": int(np.count_nonzero(slower)),
            "nn_tied_count": int(np.count_nonzero(tied)),
            "fraction_nn_faster_than_shared_by_more_than_tolerance": float(np.mean(faster)),
        }

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 9.4), facecolor="white")
        fig.subplots_adjust(left=0.085, right=0.89, bottom=0.15, top=0.845, wspace=0.34, hspace=0.50)
        time_axis, loss_axis, edge_axis, bulk_axis = axes.ravel()
        palette = ("#2563EB", "#D97706", "#059669", "#9333EA", "#DC2626")
        selected_color = palette[0]
        selected_row = None
        all_ratios = []
        for index, history in enumerate(data["histories"]):
            color = palette[index % len(palette)]
            chosen = history["seed"] == selected_seed
            width = 2.0 if chosen else 1.35
            time_axis.plot(history["epochs"], history["mean_ratio"], color=color, linewidth=width,
                           label=f"Seed {history['seed']}", alpha=1 if chosen else 0.8)
            loss_axis.plot(history["epochs"], np.maximum(history["train_loss"], 1e-16),
                           color=color, linewidth=width, alpha=0.9)
            loss_axis.plot(history["epochs"], np.maximum(history["val_loss"], 1e-16),
                           color=color, linewidth=width, linestyle="--", alpha=0.9)
            all_ratios.extend(history["mean_ratio"])
            if chosen:
                selected_color = color
                selected_row = history
        selected_index = int(np.flatnonzero(selected_row["epochs"] == selected_epoch)[0])
        time_axis.scatter([selected_epoch], [selected_row["mean_ratio"][selected_index]],
                          marker="*", s=125, color=selected_color, edgecolor="white", linewidth=0.7,
                          zorder=5, label="Selected checkpoint")
        loss_axis.scatter([selected_epoch], [max(selected_row["val_loss"][selected_index], 1e-16)],
                          marker="*", s=125, color=selected_color, edgecolor="white", linewidth=0.7, zorder=5)
        time_axis.axhline(1, color="#6B7280", linewidth=0.9, linestyle=":")
        time_axis.set_title("a  Mean validation relaxation-time ratio", loc="left", fontweight="bold")
        time_axis.set_ylabel(r"Mean $t_{\mathrm{NN}} / t_{\mathrm{teacher}}$")
        if max(all_ratios) / min(all_ratios) > 3:
            time_axis.set_yscale("log")
            time_axis.yaxis.set_major_formatter(ScalarFormatter())
        time_axis.legend(frameon=False, fontsize=8.5, loc="best")
        loss_axis.set_title("b  Circular angle imitation loss", loc="left", fontweight="bold")
        loss_axis.set_ylabel(r"Mean $1-\cos(\theta_{\mathrm{NN}}-\theta_{\mathrm{teacher}})$")
        loss_axis.set_yscale("log")
        loss_axis.legend(handles=[Line2D([], [], color="#374151", label="Training"),
                                  Line2D([], [], color="#374151", linestyle="--", label="Validation")],
                         frameon=False, fontsize=8.5)
        for axis in (time_axis, loss_axis):
            axis.set_xlabel("Training epoch")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))

        lower = min(float(teacher.min()), float(aligned_prediction.min()))
        upper = max(float(teacher.max()), float(aligned_prediction.max()))
        pad = max(0.08, (upper - lower) * 0.07)
        limits = (lower - pad, upper + pad)
        beta = arrays["features"][:, 2]
        norm = matplotlib.colors.Normalize(vmin=config["input_bounds"]["beta_J"][0],
                                           vmax=config["input_bounds"]["beta_J"][1])
        for column, (axis, title) in enumerate(((edge_axis, "c  Edge angle on validation"),
                                               (bulk_axis, "d  Bulk angle on validation"))):
            axis.plot(limits, limits, color="#6B7280", linewidth=1.0, linestyle="--", zorder=1)
            scatter = axis.scatter(teacher[:, column], aligned_prediction[:, column], c=beta,
                                   norm=norm, cmap="viridis", s=28, edgecolors="white",
                                   linewidths=0.35, alpha=0.9, zorder=3)
            axis.set_title(title, loc="left", fontweight="bold")
            axis.set_xlabel("Teacher angle [rad]")
            axis.set_ylabel("NN angle, aligned modulo 2π [rad]")
            axis.set_xlim(limits)
            axis.set_ylim(limits)
            axis.set_aspect("equal", adjustable="box")
            axis.text(0.96, 0.06, f"Circular MAE {np.mean(np.abs(error[:, column])):.3g} rad",
                      transform=axis.transAxes, ha="right", va="bottom", fontsize=8.5,
                      bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9})
        colorbar_axis = fig.add_axes([0.92, 0.155, 0.014, 0.27])
        colorbar = fig.colorbar(scatter, cax=colorbar_axis)
        colorbar.set_label(r"$\beta J$", labelpad=8)
        if len(np.unique(beta)) <= 8:
            colorbar.set_ticks(np.unique(beta))
        colorbar.outline.set_visible(False)
        for axis in axes.ravel():
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(color="#D1D5DB", alpha=0.6, linewidth=0.5)
            axis.set_axisbelow(True)

        layers = " → ".join(str(value) for value in config["architecture"]["layers"])
        parameter_count = next(row["parameter_count"] for row in summary["seeds"] if row["seed"] == selected_seed)
        epsilon = config["physics"]["trace_distance_epsilon"]
        fig.suptitle("Four-qubit Gibbs preparation: edge and bulk rotations", fontsize=15, fontweight="bold", y=0.985)
        fig.text(0.5, 0.947,
                 f"{layers} · {parameter_count:,} parameters · {manifest['fit_count']} training / "
                 f"{manifest['validation_count']} validation instances · ε = {epsilon:g}",
                 ha="center", fontsize=10, color="#4B5563")
        fig.text(0.5, 0.918,
                 f"Selected seed {selected_seed}, epoch {selected_epoch} by mean validation time ratio. Reserved test unused.",
                 ha="center", fontsize=9.5, color="#4B5563")
        fig.text(0.085, 0.084,
                 f"Selected validation time ratios: mean {ratio_summary['mean']:.4f}, "
                 f"median {ratio_summary['median']:.4f}, 90th percentile {ratio_summary['p90']:.4f}.",
                 fontsize=9, color="#374151")
        fig.text(0.085, 0.042,
                 "Teacher: achieved numerical two-angle reference, not a certified optimum. "
                 "Scatter predictions use the nearest angular branch to each teacher.\n"
                 "Training and validation losses average both angles. Seed colors are shared across the learning curves.",
                 fontsize=8, color="#6B7280", linespacing=1.5)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = {"png": output_dir / "training_validation.png", "pdf": output_dir / "training_validation.pdf",
                   "summary": output_dir / "validation_summary.json"}
        fig.savefig(outputs["png"], dpi=220, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(outputs["pdf"], bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
    outputs["summary"].write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/edge_bulk_n4_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/edge_bulk_n4_v1")
    args = parser.parse_args()
    for name, path in render(args.run_dir, args.output_dir).items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
