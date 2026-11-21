"""Plot the completed six-case control benchmark; no learning claims are made.

Panel A compares actual trace-distance hitting times against the best of the
eight fixed/simple baselines and the energy-minimizing interacting mean-field
state from the robustness benchmark.  Panel B is an in-sample reuse diagnostic: rows
are target instances and columns identify the instance that supplied a fixed
prepared state.  Both denominators are recomputed from the stored records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


SIMPLE_STATES = (
    "zero", "one", "plus", "minus", "field_aligned", "maximally_mixed",
    "balanced_zeros_ones", "onsite_thermal",
)
TRANSFER_KEY = "fixed_state_transfer_times_rows_target_columns_source"


def read_data(path: Path, robustness_path: Path | None = None):
    data = json.loads(path.read_text())
    if robustness_path is None:
        robustness_path = path.parent / "first_benchmark_robustness.json"
    robustness = json.loads(robustness_path.read_text())
    cases = data.get("cases", [])
    if len(cases) != 6 or TRANSFER_KEY not in data:
        raise ValueError("The benchmark must contain all six cases and the completed transfer matrix")
    if data.get("n") != 3:
        raise ValueError("This figure is specified for the n=3 benchmark")
    simple_times = np.array([
        min(case["states"][name]["t_epsilon"] for name in SIMPLE_STATES)
        for case in cases
    ])
    mean_field_cases = {case["case"]: case for case in robustness.get("cases", [])}
    if len(mean_field_cases) != 6 or set(mean_field_cases) != {case["case"] for case in cases}:
        raise ValueError("The robustness benchmark must contain each of the same six case IDs")
    if robustness.get("epsilon") != data.get("epsilon"):
        raise ValueError("Both benchmarks must use the same trace-distance tolerance")
    mean_field_times = np.array([
        mean_field_cases[case["case"]]["interacting_mean_field"]["t_epsilon"]
        for case in cases
    ])
    shared_times = np.array([
        case["states"]["shared_time_refined"]["t_epsilon"] for case in cases
    ])
    best_times = np.array([
        case["states"][case["best_achieved_product"]]["t_epsilon"] for case in cases
    ])
    transfer = np.asarray(data[TRANSFER_KEY], dtype=float)
    if transfer.shape != (6, 6):
        raise ValueError("The transfer matrix must have six target rows and six source columns")
    for name, values in (
        ("simple times", simple_times), ("shared times", shared_times),
        ("interacting mean-field times", mean_field_times),
        ("best achieved times", best_times), ("transfer times", transfer),
    ):
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{name} must be finite and strictly positive for ratio plots")
    baseline_times = np.minimum(simple_times, mean_field_times)
    return data, shared_times / baseline_times, best_times / baseline_times, transfer / best_times[:, None]


def render(input_path: Path, output_stem: Path, robustness_path: Path | None = None) -> tuple[Path, Path]:
    data, shared, best, transfer = read_data(input_path, robustness_path)
    cases = data["cases"]
    case_numbers = [str(case["case"]) for case in cases]
    case_labels = [
        f"{case['case']}\n({case['hx']:g}, {case['hz']:g}, {case['beta']:g})"
        for case in cases
    ]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(13.0, 6.3), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=(1.12, 1.0), wspace=0.34)
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1])

    x = np.arange(6)
    left.axhline(1, color="#4B5563", linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    left.plot(
        x - 0.13, shared, linestyle="none", marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=0.7, color="#2563EB",
        label="Shared angles (time-refined)", zorder=3,
    )
    left.plot(
        x + 0.13, best, linestyle="none", marker="D", markersize=6.4,
        markeredgecolor="white", markeredgewidth=0.7, color="#B45309",
        label="Best achieved pure product", zorder=3,
    )
    for position, value in zip(x - 0.13, shared):
        left.annotate(f"{value:.3g}", (position, value), xytext=(-4, 9),
                      textcoords="offset points", ha="center", color="#1D4ED8", fontsize=8)
    for position, value in zip(x + 0.13, best):
        left.annotate(f"{value:.3g}", (position, value), xytext=(5, -15),
                      textcoords="offset points", ha="center", color="#92400E", fontsize=8)
    lower = min(float(shared.min()), float(best.min()), 1.0) * 0.65
    upper = max(float(shared.max()), float(best.max()), 1.0) * 1.5
    left.set_yscale("log")
    left.set_ylim(lower, upper)
    mantissas = (1, 2, 3, 4, 5, 6, 8) if upper / lower < 10 else (1, 2, 5)
    ticks = [value for exponent in range(-8, 9) for value in
             (mantissa * 10.0**exponent for mantissa in mantissas)
             if lower <= value <= upper]
    left.yaxis.set_major_locator(FixedLocator(ticks))
    left.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    left.yaxis.set_minor_formatter(NullFormatter())
    left.set_xlim(-0.55, 5.55)
    left.set_xticks(x, case_labels)
    left.set_xlabel(r"Case number and $(h_x/J,\ h_z/J,\ \beta J)$", labelpad=10)
    left.set_ylabel(r"$t_\epsilon$ / best tested baseline time")
    left.set_title("a  Relaxation relative to best tested baseline", loc="left", pad=14, fontweight="bold")
    left.grid(axis="y", which="major", color="#D1D5DB", linewidth=0.6, zorder=0)
    left.spines[["top", "right"]].set_visible(False)
    left.tick_params(axis="both", which="both", length=3)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), frameon=False,
                fontsize=9, ncol=1, borderaxespad=0)

    minimum = min(float(transfer.min()), 1.0)
    maximum = max(float(transfer.max()), 1.0)
    logarithmic = maximum / minimum >= 5
    norm = LogNorm(vmin=minimum, vmax=maximum) if logarithmic else Normalize(
        vmin=minimum, vmax=maximum if maximum > minimum else minimum + 1)
    cmap = plt.get_cmap("viridis")
    im = right.imshow(transfer, norm=norm, cmap=cmap, interpolation="nearest", aspect="equal")
    for row in range(6):
        for column in range(6):
            value = transfer[row, column]
            color = "white" if float(norm(value)) < 0.63 else "#111827"
            right.text(column, row, f"{value:.1f}×", ha="center", va="center",
                       color=color, fontsize=9)
    right.set_xticks(x, case_numbers)
    right.set_yticks(x, case_numbers)
    right.set_xlabel("Source case: fixed prepared state reused", labelpad=10)
    right.set_ylabel("Target case: generator and Gibbs state", labelpad=10)
    right.set_title("b  In-sample reuse of prepared states", loc="left", pad=14, fontweight="bold")
    right.set_xticks(np.arange(-0.5, 6, 1), minor=True)
    right.set_yticks(np.arange(-0.5, 6, 1), minor=True)
    right.grid(which="minor", color="white", linewidth=0.8, alpha=0.45)
    right.tick_params(which="both", length=0)
    for spine in right.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(im, ax=right, fraction=0.047, pad=0.04)
    colorbar.set_label("Transferred time / target's best achieved time", fontsize=9, labelpad=9)
    if logarithmic:
        colorbar.set_ticks([value for value in (1, 2, 5, 10, 20, 50, 100, 200, 500)
                           if minimum <= value <= maximum])
        colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}×"))
    colorbar.ax.tick_params(labelsize=8)
    colorbar.outline.set_visible(False)

    fig.suptitle(
        rf"Three-qubit Gibbs relaxation, $n={data['n']}$, trace-distance tolerance $\epsilon={data['epsilon']:g}$",
        fontsize=14, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.917,
        "Generator held fixed within each case; lower ratios are better.  Achieved states, not certified optima.",
        ha="center", fontsize=9, color="#4B5563",
    )
    fig.text(
        0.06, 0.055,
        "Panel a: best of eight fixed/simple baselines plus energy-minimizing interacting mean field (classical optimization).\n"
        "Fixed/simple: zero, one, plus, minus, field-aligned, maximally mixed, balanced zero/one, onsite thermal.  Panel b: in-sample reuse.",
        fontsize=8.5, color="#4B5563", va="bottom", linespacing=1.6,
    )
    fig.subplots_adjust(left=0.075, right=0.94, bottom=0.29, top=0.83)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png = output_stem.with_suffix(".png")
    pdf = output_stem.with_suffix(".pdf")
    fig.savefig(png, dpi=240, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return png, pdf


def main() -> None:
    results = Path(__file__).resolve().parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=results / "first_benchmark.json")
    parser.add_argument("--robustness", type=Path, default=results / "first_benchmark_robustness.json")
    parser.add_argument("--output-stem", type=Path, default=results / "first_benchmark")
    args = parser.parse_args()
    for output in render(args.input, args.output_stem, args.robustness):
        print(output)


if __name__ == "__main__":
    main()
