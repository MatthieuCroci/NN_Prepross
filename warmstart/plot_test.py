"""Plot completed, frozen final-test results without recomputing predictions.

Reads only a supplied run's summary.json and predictions.npz. No model, physics
evaluator, training data, or dataset loader is imported. Output figures are kept
outside the frozen run directory.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = PROJECT_ROOT / "runs" / "shared_ry_test_v1"
METHODS = [
    ("nn", "NN — shared Ry (pure)"),
    ("rbf", "Selected RBF — shared Ry (pure)"),
    ("linear", "Linear — shared Ry (pure)"),
    ("nearest", "Nearest neighbor — shared Ry (pure)"),
    ("zero", "All zero (pure)"),
    ("plus", "All plus (pure)"),
    ("one", "All one (pure)"),
    ("field_aligned", "On-site field aligned (pure)"),
    ("maximally_mixed", "Maximally mixed (mixed)"),
    ("onsite_thermal", "On-site thermal product (mixed)"),
    ("balanced_zeros_ones", "Balanced zero/one mixture (mixed)"),
    ("interacting_meanfield", "Interacting mean field (pure)"),
]


def _load_results(run):
    with (run / "summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if summary.get("status") in {"running", "failed", "evaluating", "in_progress"}:
        raise ValueError("Final-test run is not complete")
    epsilon = float(summary["epsilon"])
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("Invalid trace-distance tolerance in final-test summary")
    rbf = summary["selected_rbf"]
    kernel, smoothing = str(rbf["kernel"]), float(rbf["smoothing"])
    if not kernel or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Invalid selected RBF settings")
    with np.load(run / "predictions.npz", allow_pickle=False) as predictions:
        teacher = np.asarray(predictions["time_teacher"], dtype=float)
        groups = np.asarray(predictions["group_id"])
        ids = np.asarray(predictions["id"])
        times = {name: np.asarray(predictions["time_" + name], dtype=float)
                 for name, _ in METHODS}
    if teacher.ndim != 1 or not len(teacher) or not np.isfinite(teacher).all() or (teacher <= 0).any():
        raise ValueError("Teacher times must be a finite, positive, nonempty vector")
    count = len(teacher)
    if (groups.shape != teacher.shape or ids.shape != teacher.shape
            or len(np.unique(ids)) != count):
        raise ValueError("Invalid prediction identifiers or field-pair groups")
    group_count = len(np.unique(groups))
    if int(summary["instances"]) != count or int(summary["field_pair_groups"]) != group_count:
        raise ValueError("Prediction counts disagree with the frozen summary")
    ratios = {}
    for name, values in times.items():
        if values.shape != teacher.shape or not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Logarithmic comparison requires strictly positive finite times: " + name)
        ratios[name] = values / teacher
        if not np.isfinite(ratios[name]).all() or (ratios[name] <= 0).any():
            raise ValueError("Invalid relative times for method: " + name)
    return summary, ratios, count, group_count, epsilon, kernel, smoothing


def plot_test(run=DEFAULT_RUN, output=None):
    """Generate two static panels from saved results, with all observations shown."""
    run = Path(run).resolve()
    summary, ratios, count, group_count, epsilon, kernel, smoothing = _load_results(run)
    output = (PROJECT_ROOT / "results" / run.name if output is None else Path(output)).resolve()
    if output == run or run in output.parents:
        raise ValueError("Figures must be outside the frozen run directory")
    output.mkdir(parents=True, exist_ok=True)
    png_path = output / "test_comparison.png"
    pdf_path = output / "test_comparison.pdf"

    style = {
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    }
    blue, purple = "#1768AC", "#8856A7"
    with plt.rc_context(style):
        figure, (left, right) = plt.subplots(1, 2, figsize=(14.5, 7.2),
                                             gridspec_kw={"width_ratios": [1, 1.15]})
        overheads = {name: 100 * (ratios[name] - 1) for name in ("nn", "rbf")}
        minimum = min(0.0, *(float(values.min()) for values in overheads.values()))
        maximum = max(0.0, *(float(values.max()) for values in overheads.values()))
        padding = max(0.05, 0.04 * (maximum - minimum))
        limits = (minimum - padding, maximum + padding)
        for name, color, label in [("nn", blue, "Neural network"),
                                   ("rbf", purple, "Validation-selected RBF")]:
            ordered = np.sort(overheads[name])
            # Extend the empirical CDF across the entire plotted interval; do
            # not crop tails, clip negative overheads, or choose an apparent winner.
            x = np.r_[limits[0], ordered, limits[1]]
            y = np.r_[0.0, np.arange(1, count + 1) / count, 1.0]
            left.step(x, y, where="post", color=color, linewidth=2.0, label=label)
        left.axvline(0, color="#666666", linewidth=0.9, linestyle=":")
        left.set_xlim(limits)
        left.set_ylim(-0.015, 1.025)
        left.set_yticks(np.linspace(0, 1, 6))
        left.set_title("(a) NN and RBF: full test-error distribution")
        left.set_xlabel(r"Relative relaxation-time overhead $100\,(t/t_{\rm teacher}-1)$ (%)")
        left.set_ylabel("Fraction of test instances")
        left.legend(loc="lower right", frameon=False)
        left.grid(True, color="#D8DDE3", linewidth=0.65, alpha=0.75)

        boxes = right.boxplot([ratios[name] for name, _ in METHODS], vert=False,
                              patch_artist=True, widths=0.62, whis=(0, 100),
                              showfliers=True,
                              medianprops={"color": "#222222", "linewidth": 1.4},
                              whiskerprops={"color": "#777777", "linewidth": 1.0},
                              capprops={"color": "#777777", "linewidth": 1.0})
        for patch, (name, _) in zip(boxes["boxes"], METHODS):
            if name == "nn":
                color = blue
            elif name == "rbf":
                color = purple
            elif name in {"maximally_mixed", "onsite_thermal", "balanced_zeros_ones"}:
                color = "#D69C58"
            else:
                color = "#8DA7B6"
            patch.set_facecolor(color)
            patch.set_edgecolor(color)
            patch.set_alpha(0.75)
        right.set_yticks(np.arange(1, len(METHODS) + 1))
        right.set_yticklabels([label for _, label in METHODS])
        right.invert_yaxis()
        right.set_xscale("log")
        right.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        right.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
        right.axvline(1.0, color="#555555", linestyle="--", linewidth=1.1,
                      label="Teacher reference = 1")
        right.set_title("(b) All fixed comparison methods")
        right.set_xlabel("Relaxation time / teacher time (log scale)")
        right.grid(True, axis="x", which="major", color="#D8DDE3", linewidth=0.65, alpha=0.75)
        right.legend(loc="upper right", frameon=False)
        left.set_axisbelow(True)
        right.set_axisbelow(True)
        figure.suptitle("Frozen final test: relaxation-time comparison", fontsize=15, y=0.98)
        footer = (f"{count} test instances in {group_count} held-out field-pair groups; "
                  f"trace-distance tolerance ε = {epsilon:g}. "
                  f"Validation-selected RBF: {kernel} kernel, smoothing = {smoothing:g}.\n"
                  "Boxes show the median and interquartile range; whiskers span the full observed range. "
                  "Ratios compare evolution time, excluding preparation and classical inference costs.")
        figure.text(0.5, 0.025, footer, ha="center", va="bottom", fontsize=8.8, color="#444444")
        figure.tight_layout(rect=(0, 0.115, 1, 0.94), w_pad=3.2)
        figure.savefig(png_path, dpi=220, bbox_inches="tight", facecolor="white")
        figure.savefig(pdf_path, bbox_inches="tight", facecolor="white",
                       metadata={"Title": "Frozen final test: relaxation-time comparison",
                                 "Subject": "Saved NN, interpolation, and fixed-preparation comparisons"})
        plt.close(figure)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN,
                        help="Completed test run (default: runs/shared_ry_test_v1)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Separate output directory (default: results/<run-name>)")
    arguments = parser.parse_args()
    print(json.dumps(plot_test(arguments.run, arguments.output), indent=2))


if __name__ == "__main__":
    main()
