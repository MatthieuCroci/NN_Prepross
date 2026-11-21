"""Plot completed buffered-patch study artifacts, without simulation or selection.

Run from the project root:
    python3 -m warmstart.patch_study.plot_results

Only frozen saved JSON records are read. No NPZ features are ranked again and
no physical models are imported. Outputs are separate from the frozen records.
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
COLORS = {0: "#0F766E", 1: "#2563EB", 2: "#9333EA", "full": "#374151"}


def load_results(input_dir):
    """Require a complete frozen run and consistent saved per-instance metrics."""
    input_dir = Path(input_dir).resolve()
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Study manifest is unavailable: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "completed":
        raise ValueError(f"Patch study is incomplete: status={manifest.get('status')!r}")
    hashes = manifest.get("artifacts_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("The completed study lacks a frozen artifact checksum manifest")

    def read_json(relative):
        path = input_dir / relative
        if not path.is_file():
            raise ValueError(f"Completed study lacks {relative}")
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != hashes.get(relative):
            raise ValueError(f"Artifact is missing from checksums or changed: {relative}")
        return json.loads(payload)

    config, design, summary = [read_json(name) for name in ("config.json", "design.json", "summary.json")]
    if config.get("schema_version") != 1 or config.get("buffers") != [0, 1, 2]:
        raise ValueError("Unsupported plotting schema or buffer choices")
    if (summary.get("all_physics_checks_passed") is not True
            or manifest.get("predeclared_before_production") is not True
            or manifest.get("model_selection") is not False):
        raise ValueError("The saved run does not confirm checked, predeclared evaluation")
    record_paths = sorted((input_dir / "records").glob("*.json"))
    records = [read_json(str(path.relative_to(input_dir))) for path in record_paths]
    if len(records) != manifest.get("record_count") or len(records) != len(design):
        raise ValueError("Record count does not match the frozen design/manifest")
    record_map = {row["id"]: row for row in records}
    if len(record_map) != len(records) or set(record_map) != {row["id"] for row in design}:
        raise ValueError("Record IDs are duplicated or do not match the design")
    for expected in design:
        row = record_map[expected["id"]]
        if any(row.get(key) != expected.get(key) for key in ("n", "scope", "parameters")):
            raise ValueError(f"Record disagrees with design: {row['id']}")
    exact_sizes = sorted(int(n) for n in config["exact_counts"])
    for n in exact_sizes:
        subset = [row for row in records if row["n"] == n]
        if (len(subset) != config["exact_counts"][str(n)]
                or summary["exact"][str(n)]["instance_count"] != len(subset)):
            raise ValueError(f"Incomplete n={n} exact-reference records")
        for row in subset:
            if (row.get("scope") != "exact_audit" or row.get("all_physics_checks_passed") is not True
                    or row.get("exact_reference_available") is not True):
                raise ValueError(f"Exact checks are missing: {row['id']}")
            for buffer in config["buffers"]:
                metric = row["buffers"][str(buffer)]["variants"]["deployable"]
                ratio = metric["true_time_over_exact_reward_winner"]
                expected_ratio = metric["selected_true_time"] / row["truth"]["exact_reward_winner_time"]
                if (not np.isfinite(ratio) or ratio <= 0
                        or not np.isclose(ratio, expected_ratio, rtol=1e-12, atol=1e-12)):
                    raise ValueError(f"Inconsistent recorded convergence-time ratio: {row['id']}")
                if metric["spearman"] is None or not np.isfinite(metric["spearman"]):
                    raise ValueError("Unresolved rank correlation requires an explicit plot treatment")
        for buffer in config["buffers"]:
            aggregate = summary["exact"][str(n)]["buffers"][str(buffer)]["variants"]["deployable"]
            for name in ("spearman", "true_time_over_exact_reward_winner"):
                values = np.asarray([row["buffers"][str(buffer)]["variants"]["deployable"][name]
                                     for row in subset])
                for statistic, value in (("mean", values.mean()), ("max", values.max())):
                    if not np.isclose(aggregate[name][statistic], value, rtol=1e-12, atol=1e-12):
                        raise ValueError(f"Saved aggregate disagrees with records: n={n}, b={buffer}, {name}")
    scaling = [row for row in records if row["scope"] == "scaling_only"]
    if sorted(row["n"] for row in scaling) != sorted(config["scaling_sizes"]):
        raise ValueError("Incomplete scaling measurements")
    for row in scaling:
        if (row.get("exact_reference_available") is not False or row.get("accuracy_claim") is not False
                or row.get("global_density_allocated") is not False):
            raise ValueError("Scaling-only records must not assert unmeasured accuracy or use a global density")
    for row in records:
        costs = [value["costs"] for value in row["buffers"].values()]
        if "exact_costs" in row:
            costs.append(row["exact_costs"])
        for cost in costs:
            if any(not np.isfinite(cost[name]) or cost[name] < 0 for name in (
                    "standalone_build_seconds", "precompute_seconds", "query_seconds")):
                raise ValueError(f"Invalid saved timing: {row['id']}")
            if cost["queried_states"] != sum(config["candidate_counts"].values()):
                raise ValueError("Query costs do not refer to the configured candidate count")
    return {"config": config, "summary": summary, "records": records,
            "exact_sizes": exact_sizes, "scaling": scaling}


def _cost_series(data, method):
    """Average recorded setup/query costs; no extrapolation or performance fit."""
    by_size = {}
    for record in data["records"]:
        if method == "full":
            cost = record.get("exact_costs")
        else:
            entry = record["buffers"].get(str(method))
            cost = None if entry is None else entry["costs"]
        if cost is not None:
            by_size.setdefault(record["n"], []).append(cost)
    sizes = sorted(by_size)
    setup = [np.mean([cost["standalone_build_seconds"] + cost["precompute_seconds"]
                      for cost in by_size[n]]) for n in sizes]
    queries = [1000 * np.mean([cost["query_seconds"] for cost in by_size[n]]) for n in sizes]
    return np.asarray(sizes), np.asarray(setup), np.asarray(queries)


def render(input_dir, output_dir):
    """Save a four-panel figure of accuracy and measured computational costs."""
    data = load_results(input_dir)
    config, summary, sizes = data["config"], data["summary"], data["exact_sizes"]
    buffers = config["buffers"]
    count = sum(config["candidate_counts"].values())
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.labelsize": 9, "axes.titlesize": 10,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}):
        fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.9))
        fig.subplots_adjust(left=.09, right=.975, top=.845, bottom=.25, wspace=.28, hspace=.42)
        rank, penalty, setup, query = axes.ravel()
        all_correlations, all_ratios = [], []
        for offset, buffer in zip((-.13, 0., .13), buffers):
            rows = [summary["exact"][str(n)]["buffers"][str(buffer)]["variants"]["deployable"] for n in sizes]
            correlations = [row["spearman"]["mean"] for row in rows]
            means = [row["true_time_over_exact_reward_winner"]["mean"] for row in rows]
            worst = [row["true_time_over_exact_reward_winner"]["max"] for row in rows]
            all_correlations.extend(correlations)
            all_ratios.extend(means + worst)
            rank.plot(sizes, correlations, marker="o", markersize=5, linewidth=1.4,
                      color=COLORS[buffer], label=f"Buffer b={buffer}")
            x = np.asarray(sizes) + offset
            penalty.vlines(x, means, worst, color=COLORS[buffer], linewidth=1.1, alpha=.7)
            penalty.scatter(x, means, color=COLORS[buffer], s=28, marker="o", zorder=3)
            penalty.scatter(x, worst, edgecolor=COLORS[buffer], facecolor="white", s=33,
                            marker="^", linewidth=1.1, zorder=4)
        rank.axhline(1, linestyle=":", color="#6B7280", linewidth=.9)
        rank.set_ylim(max(-1.02, min(all_correlations) - .025), 1.012)
        rank.set_ylabel("Mean Spearman correlation\nwith exact reward")
        rank.set_title("a  Agreement of candidate rankings", loc="left", fontweight="bold")
        penalty.axhline(1, linestyle=":", color="#6B7280", linewidth=.9)
        if max(all_ratios) / min(all_ratios) > 4:
            penalty.set_yscale("log")
        penalty.set_ylim(min(1., min(all_ratios)) * .94, max(1., max(all_ratios)) * 1.12)
        penalty.set_ylabel("Selected convergence time /\nexact-reward winner time")
        penalty.set_title("b  True convergence-time consequences", loc="left", fontweight="bold")
        penalty.legend(handles=[Line2D([], [], color="#4B5563", marker="o", linestyle="none", label="Mean"),
                                Line2D([], [], color="#4B5563", marker="^", markerfacecolor="white",
                                       linestyle="none", label="Worst case")],
                       frameon=False, fontsize=8, ncol=2, loc="upper right")
        for axis in (rank, penalty):
            axis.set_xticks(sizes, [f"{n}\n({config['exact_counts'][str(n)]} cases)" for n in sizes])
            axis.set_xlabel("Chain length n")
        measured_sizes = sorted(sizes + config["scaling_sizes"])
        for method in [*buffers, "full"]:
            x, setup_values, query_values = _cost_series(data, method)
            style = "--" if method == "full" else "-"
            marker = "s" if method == "full" else "o"
            for axis, values in ((setup, setup_values), (query, query_values)):
                if np.any(values <= 0):
                    raise ValueError("Logarithmic timing plots require positive measured times")
                axis.plot(x, values, linestyle=style, marker=marker, markersize=4.5, linewidth=1.3,
                          color=COLORS[method])
        for axis in (setup, query):
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.xaxis.set_major_locator(FixedLocator(measured_sizes))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_xlim(min(measured_sizes) * .91, max(measured_sizes) * 1.1)
            axis.axvspan(8, max(measured_sizes) * 1.1, color="#F1F5F9", zorder=0)
            axis.text(.98, .04, "n > 6: cost only; accuracy untested", ha="right", va="bottom",
                      transform=axis.transAxes, fontsize=8, color="#64748B")
            axis.set_xlabel("Chain length n")
        setup.set_ylabel("Standalone build + Heisenberg setup\n(seconds)")
        setup.set_title("c  Setup cost per Hamiltonian", loc="left", fontweight="bold")
        query.set_ylabel(f"One batch of {count} preparations\n(milliseconds)")
        query.set_title("d  Cached observable-query cost", loc="left", fontweight="bold")
        for axis in axes.ravel():
            axis.grid(color="#CBD5E1", linewidth=.6, alpha=.65)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Buffered-patch approximation to a local-observable reward", y=.978,
                     fontsize=15, fontweight="bold")
        fig.text(.5, .939, f"β = {config['beta']:g}  ·  per-site time τ = {config['tau']:g}  ·  "
                 f"{count} fixed product preparations per Hamiltonian  ·  ε = {config['epsilon']:g}",
                 ha="center", fontsize=10, color="#475569")
        legend = [Line2D([], [], color=COLORS[b], marker="o", linewidth=1.4, label=f"Buffer b={b}") for b in buffers]
        legend.append(Line2D([], [], color=COLORS["full"], linestyle="--", marker="s", linewidth=1.4,
                             label="Full-system reference"))
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .915), ncol=4,
                   frameon=False, fontsize=9, columnspacing=2.2)
        fractions = []
        for n in sizes:
            values = [summary["exact"][str(n)]["buffers"][str(b)]["mean_full_chain_observable_fraction"] for b in buffers]
            fractions.append(f"n={n}: " + " / ".join(f"{100 * value:.0f}%" for value in values))
        fig.text(.09, .17, "Observables using a full-chain patch (b=0 / 1 / 2):  " + "     ·     ".join(fractions),
                 fontsize=8.5, color="#334155")
        fig.text(.09, .122,
                 "Accuracy panels use patch dynamics AND patch Gibbs targets; exact-target substitutions are excluded.\n"
                 "The denominator in panel b is the exact local-reward winner in the same fixed pool, not the fastest possible preparation.",
                 fontsize=8.5, color="#475569", linespacing=1.6)
        fig.text(.09, .047,
                 "Setup sums original build times for each required interval plus measured operator precomputation; it is not the incremental shared-cache time.\n"
                 "Costs are means for n≤6 and one Hamiltonian each for n=10,20,40, with one BLAS thread. Query costs exclude setup and global convergence checks.\n"
                 "Finite-pool empirical comparison only: larger buffers may include most of a short chain, and cost scaling does not establish accuracy at larger n.",
                 fontsize=8, color="#64748B", linespacing=1.6)
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        png, pdf = output_dir / "patch_comparison.png", output_dir / "patch_comparison.pdf"
        fig.savefig(png, dpi=230, bbox_inches="tight", pad_inches=.15)
        fig.savefig(pdf, bbox_inches="tight", pad_inches=.15)
        plt.close(fig)
    return png, pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "results/patch_study_v1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/patch_study_v1/figures")
    args = parser.parse_args()
    for path in render(args.input_dir, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
