"""Plot completed reward-study audit artifacts without physics or reselection.

From the project root:
    python3 -m warmstart.reward_study.plot_results

Reads saved JSON only. The frozen primary is taken from selection.json, and
the original configured method order is preserved. Incomplete runs or absent
audit records are rejected. Output figures are separate from frozen records.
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
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHOD_LABELS = {
    "site_mse_t8": "One-site moment MSE · t=8",
    "site_mse_t16": "One-site moment MSE · t=16",
    "local_moment_mse_t8": "All local moment MSE · t=8",
    "local_moment_mse_t16": "All local moment MSE · t=16",
    "max_pair_distance_t8": "Worst pair distance · t=8",
    "max_pair_distance_t16": "Worst pair distance · t=16",
    "window_mean_pair_distance_4_8_16": "Mean worst-pair error · t=4,8,16",
    "window_max_pair_distance_4_8_16": "Peak worst-pair error · t=4,8,16",
    "moment_stationarity_t0": "Initial stationarity residual",
    "negative_initial_progress_0_2": "Initial error drop · t=0→2",
    "extrapolated_total_4_8": "Time extrapolation · t=4→8",
    "extrapolated_total_8_16": "Time extrapolation · t=8→16",
    "progressive_screen": "Progressive screening · t=4→8→16",
}


def load_results(input_dir: Path) -> dict:
    """Validate completion, recorded choices, case counts, and saved ratios."""
    input_dir = Path(input_dir).resolve()
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Reward-study run is unavailable: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Reward study is incomplete: status={manifest.get('status')!r}")
    if manifest.get("audit_evaluated") is not True:
        raise ValueError("The completed manifest does not confirm audit evaluation")
    hashes = manifest.get("artifacts_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Completed artifacts must have a frozen checksum manifest")

    def read_json(relative: str) -> dict:
        path = input_dir / relative
        if not path.is_file():
            raise ValueError(f"Completed run lacks required artifact: {relative}")
        payload = path.read_bytes()
        if hashes is not None:
            if relative not in hashes or hashlib.sha256(payload).hexdigest() != hashes[relative]:
                raise ValueError(f"Frozen artifact is missing from hashes or changed: {relative}")
        return json.loads(payload)

    config = read_json("config.json")
    selection = read_json("selection.json")
    summary = read_json("summary.json")
    if summary.get("status") != "completed":
        raise ValueError("The saved benchmark summary is incomplete")
    if summary.get("physical_checks", {}).get("all_valid") is not True:
        raise ValueError("The saved audit physical checks have not all passed")
    methods = config["methods"]
    primary = selection["primary_method"]
    if (not methods or len(methods) != len(set(methods)) or primary not in methods
            or summary.get("primary_method") != primary):
        raise ValueError("The saved primary selection and summary do not agree")
    if any(name not in METHOD_LABELS for name in methods):
        raise ValueError("Unrecognized reward method; add a descriptive label before plotting")
    if config.get("selection", {}).get("audit_used_for_selection") is not False:
        raise ValueError("The study must declare that audit data did not select the primary reward")
    if any(not summary.get("methods", {}).get(name, {}).get("audit") for name in methods):
        raise ValueError("Completed audit aggregates are missing for one or more methods")
    records = [read_json(str(path.relative_to(input_dir)))
               for path in sorted((input_dir / "records").glob("*.json"))]
    identifiers = [row.get("id") for row in records]
    if any(not isinstance(identifier, str) for identifier in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Case records must have distinct string IDs")
    if any(row.get("split") not in ("development", "audit") for row in records):
        raise ValueError("Unexpected split in saved case records")
    beta_values = config["design"]["beta_values"]
    for split in ("development", "audit"):
        subset = [row for row in records if row["split"] == split]
        group_count = config["design"]["hamiltonians"][split]
        groups = {row["group_id"] for row in subset}
        if len(subset) != group_count * len(beta_values) or len(groups) != group_count:
            raise ValueError(f"Incomplete {split} records or Hamiltonian groups")
        for group in groups:
            temperatures = sorted(row["parameters"]["beta"] for row in subset if row["group_id"] == group)
            if temperatures != sorted(beta_values):
                raise ValueError(f"Incomplete temperature curve for {group}")
    audit = [row for row in records if row["split"] == "audit"]
    if not audit:
        raise ValueError("No completed audit cases are available")
    names = methods + ["progressive_screen"]
    ratios, selected_times = {}, {}
    pool_best = np.array([row["truth"]["pool_best_time"] for row in audit], dtype=float)
    if not np.isfinite(pool_best).all() or np.any(pool_best <= 0):
        raise ValueError("Audit pool-best times must be finite and positive")
    for name in names:
        values = [row["progressive_screen"] if name == "progressive_screen" else row["selections"][name]
                  for row in audit]
        times = np.array([value["selected_time"] for value in values], dtype=float)
        saved_best = np.array([value["pool_best_time"] for value in values], dtype=float)
        ratio = np.array([value["ratio_to_pool_best"] for value in values], dtype=float)
        if (not np.isfinite(times).all() or np.any(times <= 0)
                or not np.isfinite(ratio).all() or np.any(ratio < 1 - 1e-10)
                or not np.allclose(saved_best, pool_best, rtol=1e-12, atol=1e-12)
                or not np.allclose(ratio, times / pool_best, rtol=1e-12, atol=1e-12)):
            raise ValueError(f"Inconsistent saved audit times/ratios for {name}")
        selected_times[name], ratios[name] = times, ratio
    return {"config": config, "primary": primary, "audit": audit, "names": names,
            "ratios": ratios, "selected_times": selected_times, "pool_best": pool_best}


def render(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    """Write the audit figure from saved selections; no candidates are reranked."""
    data = load_results(input_dir)
    config, primary, names = data["config"], data["primary"], data["names"]
    primary_color, screen_color, other_color = "#2563EB", "#D97706", "#6B7280"
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=(14.6, 7.6), facecolor="white")
        grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.40)
        left, right = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
        fig.subplots_adjust(left=0.255, right=0.965, top=0.80, bottom=0.27)
        positions = np.arange(len(names), dtype=float)
        statistics = np.array([[np.median(data["ratios"][name]), np.quantile(data["ratios"][name], .9),
                                np.max(data["ratios"][name])] for name in names])
        for index, name in enumerate(names):
            color = primary_color if name == primary else screen_color if name == "progressive_screen" else other_color
            if name == primary:
                left.axhspan(index - .40, index + .40, color=primary_color, alpha=.09, zorder=0)
            median, p90, worst = statistics[index]
            left.plot([median, worst], [index, index], color=color, linewidth=1.2, alpha=.7)
            left.scatter([median], [index], s=34, marker="o", color=color, zorder=3)
            left.scatter([p90], [index], s=34, marker="^", facecolor="white", edgecolor=color, linewidth=1.1, zorder=4)
            left.scatter([worst], [index], s=27, marker="D", facecolor="white", edgecolor=color, linewidth=1.1, zorder=4)
        left.axvline(1, color="#374151", linestyle=":", linewidth=1)
        left.axhline(len(names) - 1.5, color="#D1D5DB", linewidth=.7)
        left.set_yticks(positions, [METHOD_LABELS[name] for name in names])
        left.set_ylim(len(names) - .35, -.7)
        for label, name in zip(left.get_yticklabels(), names):
            if name in (primary, "progressive_screen"):
                label.set_color(primary_color if name == primary else screen_color)
                label.set_fontweight("bold")
        maximum = float(statistics.max())
        if maximum > 3:
            left.set_xscale("log")
            ticks = [mantissa * 10. ** exponent for exponent in range(8)
                     for mantissa in (1, 1.5, 2, 3, 5, 7) if 1 <= mantissa * 10. ** exponent <= maximum * 1.1]
            left.xaxis.set_major_locator(FixedLocator(ticks))
            left.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            left.xaxis.set_minor_formatter(NullFormatter())
            left.set_xlim(.96, maximum * 1.12)
        else:
            left.xaxis.set_major_locator(MaxNLocator(nbins=5))
            left.set_xlim(.98, max(1.06, maximum * 1.03))
        left.set_xlabel(r"Selected $t_\epsilon$ / best time in the fixed pool")
        left.set_title("a  Audit performance of each declared reward", loc="left", fontweight="bold", pad=13)
        left.grid(axis="x", color="#D1D5DB", linewidth=.6, alpha=.7)
        left.legend(handles=[Line2D([], [], marker="o", linestyle="none", color=other_color, label="Median"),
                             Line2D([], [], marker="^", linestyle="none", color=other_color,
                                    markerfacecolor="white", label="90th percentile"),
                             Line2D([], [], marker="D", linestyle="none", color=other_color,
                                    markerfacecolor="white", label="Worst case")],
                    frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.12),
                    columnspacing=1.1, handletextpad=.4)

        pool = data["pool_best"]
        first, second = data["selected_times"][primary], data["selected_times"]["progressive_screen"]
        lower = float(min(pool.min(), first.min(), second.min()))
        upper = float(max(pool.max(), first.max(), second.max()))
        logarithmic = upper / lower > 5
        limits = (lower * .88, upper * 1.12) if logarithmic else (max(0., lower - .08 * (upper - lower)), upper * 1.08)
        reference = np.geomspace(*limits, 200) if logarithmic else np.linspace(*limits, 200)
        right.fill_between(reference, reference, 1.05 * reference, color="#10B981", alpha=.08, zorder=0)
        right.plot(reference, reference, linestyle="--", linewidth=1, color="#6B7280", label="Pool-best reference", zorder=1)
        right.scatter(pool, first, color=primary_color, s=32, edgecolor="white", linewidth=.45,
                      alpha=.85, label="Frozen primary reward", zorder=3)
        right.scatter(pool, second, color=screen_color, s=35, marker="x", linewidth=1.1,
                      alpha=.9, label="Progressive screening", zorder=4)
        if logarithmic:
            right.set_xscale("log")
            right.set_yscale("log")
        right.set_xlim(limits)
        right.set_ylim(limits)
        right.set_aspect("equal", adjustable="box")
        right.set_xlabel(r"Best time in the fixed pool, $t_\epsilon$")
        right.set_ylabel(r"Time of the selected preparation, $t_\epsilon$")
        right.set_title("b  Frozen choices on the audit cases", loc="left", fontweight="bold", pad=13)
        right.legend(frameon=False, fontsize=8.5, loc="upper left")
        right.grid(color="#D1D5DB", linewidth=.6, alpha=.7)
        for axis in (left, right):
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(which="both", length=3)
            axis.set_axisbelow(True)
        count = len(data["audit"])
        groups = config["design"]["hamiltonians"]["audit"]
        temperatures = len(config["design"]["beta_values"])
        candidates = sum(config["candidates"].values())
        fig.suptitle("Four-qubit audit of affordable relaxation rewards", fontsize=15, fontweight="bold", y=.975)
        fig.text(.5, .929,
                 f"{groups} audit Hamiltonians × {temperatures} temperatures = {count} cases · "
                 f"{candidates} fixed preparations per case · trace-distance tolerance ε = {config['epsilon']:g}",
                 ha="center", fontsize=10, color="#4B5563")
        fig.text(.5, .885, f"Primary frozen on development cases: {METHOD_LABELS[primary]}",
                 ha="center", fontsize=10, color=primary_color)
        fig.text(.255, .115,
                 "Lower ratios are better. The diagonal is the best achieved candidate-pool time; the pale band is within 5%.\n"
                 "The candidate-pool minimum is not an optimized or certified global optimum. No audit reselection is performed.",
                 fontsize=8.5, color="#4B5563", linespacing=1.6)
        fig.text(.255, .045,
                 "Exact dense n=4 dynamics and Gibbs targets provide the reference. This figure does not demonstrate scalable reward evaluation.\n"
                 "Percentiles summarize parameter cases; the three temperatures of each Hamiltonian are correlated.",
                 fontsize=8, color="#6B7280", linespacing=1.6)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        png, pdf = output_dir / "reward_comparison.png", output_dir / "reward_comparison.pdf"
        fig.savefig(png, dpi=230, bbox_inches="tight", pad_inches=.15)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
    return png, pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/reward_study_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/reward_study_v1/figures")
    args = parser.parse_args()
    for path in render(args.input_dir, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
