"""Summarize held-out patch scores across chain lengths and buffers."""

from __future__ import annotations

import csv
import json

import numpy as np
from scipy.stats import rankdata


SETTINGS = (
    ("buffer3_t4", "primary", 0, "3-site buffer, t=4", False),
    ("buffer3_t4_subset", "primary", 0, "3-site buffer, t=4 (paired subset)", True),
    ("buffer3_t8", "standard_late", 0, "3-site buffer, t=8", True),
    ("buffer5_t4", "wider", 0, "5-site buffer, t=4", True),
    ("buffer5_t8", "wider", 1, "5-site buffer, t=8", True),
)
PLOT_LABELS = {
    "nn": "NN", "teacher": "Patch optimizer", "gibbs": "Gibbs marginals",
    "field": "Field aligned", "random": "Fair random", "all_up": "All up", "all_down": "All down",
}


def _errors(cases, panel, time_index):
    return {name: np.sqrt([case[panel]["mse"][name][time_index] for case in cases])
            for name in PLOT_LABELS}


def _split(group):
    def fewer(first, second):
        return int(np.sum(first < second))

    result = {}
    for name, err in group.items():
        relative = err / np.maximum(group["gibbs"], 1e-12)
        result[name] = {
            "mean_rms": float(err.mean()), "mean_rms_ratio_to_gibbs": float(relative.mean()),
            "median_rms_ratio_to_gibbs": float(np.median(relative)),
            "nn_wins_against_method": fewer(group["nn"], err),
        }
    return result


def _ranking(first, second):
    first_ranks = rankdata(np.column_stack(list(first.values())), axis=1)
    second_ranks = rankdata(np.column_stack(list(second.values())), axis=1)
    centered_a = first_ranks - first_ranks.mean(axis=1, keepdims=True)
    centered_b = second_ranks - second_ranks.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(centered_a, axis=1) * np.linalg.norm(centered_b, axis=1)
    rho = np.sum(centered_a * centered_b, axis=1) / denominator
    return {
        "median_spearman": float(np.median(rho)),
        "identical_full_order": int(np.sum(np.all(first_ranks == second_ranks, axis=1))),
        "nn_vs_gibbs_order_preserved": int(np.sum((first["nn"] < first["gibbs"]) ==
                                                 (second["nn"] < second["gibbs"]))),
        "nn_vs_teacher_order_preserved": int(np.sum((first["nn"] < first["teacher"]) ==
                                                   (second["nn"] < second["teacher"]))),
        "cases": int(len(rho)),
    }


def _plot(summary, run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter

    palette = {"nn": "#0072B2", "teacher": "#009E73", "gibbs": "#555C67",
               "field": "#D55E00", "random": "#A04E98", "all_up": "#B47526", "all_down": "#65748E"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.05), sharey=True, layout="constrained")
    for ax, key in zip(axs, ("buffer3_t4", "buffer5_t4", "buffer5_t8")):
        panel = summary["scores"][key]
        sizes = sorted(panel["by_n"])
        for name, label in PLOT_LABELS.items():
            values = [panel["by_n"][n]["methods"][name]["mean_rms_ratio_to_gibbs"] for n in sizes]
            ax.plot(sizes, values, marker="o" if name == "nn" else "s" if name == "teacher" else ".",
                    ms=5, label=label, lw=2 if name in ("nn", "teacher") else 1,
                    color=palette[name], ls="--" if name == "teacher" else ":" if name == "gibbs" else "-",
                    alpha=1 if name in ("nn", "teacher", "gibbs") else 0.70)
        count = panel["by_n"][sizes[0]]["cases"]
        ax.set(title=f"{panel['label']}\n{count} held-out chains per size",
               xticks=sizes, yscale="log", xlabel="Number of spins")
        ax.yaxis.set_major_locator(FixedLocator((0.15, 0.3, 0.5, 1, 2, 3, 7)))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Mean paired RMS error ratio to Gibbs product")
    handles, labels = axs[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("Classical Ising warm starts on held-out chains · patch dynamics", fontweight="bold")
    fig.savefig(run / "size_comparison.png", dpi=170)
    fig.savefig(run / "size_comparison.pdf")
    plt.close(fig)


def report(run):
    data = json.loads((run / "evaluation.json").read_text())
    cases = data["cases"]
    sizes = sorted({case["n"] for case in cases})
    summary = {"scope": data["scope"], "scores": {}, "ranking": {}, "cost_by_n": {}}
    rows = []
    for key, panel, time, label, subset in SETTINGS:
        by_n = {}
        for n in sizes:
            chosen = [case for case in cases if case["n"] == n and (not subset or "wider" in case)]
            group = _errors(chosen, panel, time)
            drift = np.sqrt([case[panel]["thermal_drift_mse"][time] for case in chosen])
            by_n[n] = {"cases": len(chosen), "methods": _split(group),
                       "mean_equilibrium_boundary_drift_rms": float(drift.mean())}
            for method, metrics in by_n[n]["methods"].items():
                rows.append({"evaluation": key, "n": n, "method": method, "cases": len(chosen), **metrics})
        aggregate = {name: float(np.mean([row["methods"][name]["mean_rms_ratio_to_gibbs"]
                                         for row in by_n.values()])) for name in PLOT_LABELS}
        summary["scores"][key] = {"label": label, "by_n": by_n, "equal_size_mean_ratios": aggregate}
    for n in sizes:
        all_n = [case for case in cases if case["n"] == n]
        paired = [case for case in all_n if "wider" in case]
        first = _errors(paired, "primary", 0)
        late = _errors(paired, "standard_late", 0)
        wide = _errors(paired, "wider", 0)
        wide_late = _errors(paired, "wider", 1)
        summary["ranking"][n] = {
            "buffer3_vs5_t4": _ranking(first, wide),
            "buffer3_vs5_t8": _ranking(late, wide_late),
            "training_to_wide_late": _ranking(first, wide_late),
        }
        summary["cost_by_n"][n] = {
            "median_prediction_seconds": float(np.median([case["prediction_seconds"] for case in all_n])),
            "median_teacher_seconds": float(np.median([case["teacher_seconds"] for case in all_n])),
            "median_training_buffer_setup_seconds": float(np.median([case["primary"]["setup_seconds"] for case in all_n])),
            "median_wider_buffer_setup_seconds": float(np.median([case["wider"]["setup_seconds"] for case in paired])),
        }
    with (run / "scoreboard.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    _plot(summary, run)
    for key in ("buffer3_t4", "buffer5_t4", "buffer5_t8"):
        panel = summary["scores"][key]
        ratios = {n: round(row["methods"]["nn"]["mean_rms_ratio_to_gibbs"], 4)
                  for n, row in panel["by_n"].items()}
        print(f"{panel['label']} | NN/Gibbs product RMS ratios {ratios}", flush=True)
    return summary
