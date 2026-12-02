"""Paired cold-transfer results for fresh four-spin and six-spin Hamiltonians."""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


METHODS = {
    "optimized": "Direct fit", "cold_nn": "Cold-trained NN", "warm_nn": "Warm-trained NN",
    "constant": "Constant correction",
    "mean_field": "Mean field", "balanced_ordered": "Fair up/down",
    "mixed": "Fully mixed", "all_up": "All up",
}
COLORS = {4: "#236ba2", 6: "#a54c33"}
VARY = ("optimized", "cold_nn", "warm_nn")


def _paired(times, candidate, reference):
    a, b = times[candidate], times[reference]
    tolerance = 1e-7
    defined = b > 0
    reductions = 100 * (1 - a[defined] / b[defined])
    return {
        "wins": int(np.sum(a < b - tolerance)),
        "ties": int(np.sum(np.abs(a - b) <= tolerance)),
        "losses": int(np.sum(a > b + tolerance)),
        "n_defined_percent_reductions": int(defined.sum()),
        "median_percent_time_reduction": float(np.median(reductions)) if defined.any() else None,
        "percent_time_reduction_quartiles": np.quantile(reductions, [.25,.75]).tolist()
        if defined.any() else None,
    }


def _save_figure(out, by_size):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1.65]})
    max_ratio = 1.0
    for ax, (n, times) in zip(axes[:2], by_size.items()):
        means = times["mean_field"]
        valid = means > 0
        x = np.arange(len(VARY))
        if valid.any():
            ratios = np.array([times[k][valid] / means[valid] for k in VARY]).T
            for h in ratios:
                ax.plot(x, h, "o-", color=COLORS[n], lw=1, ms=3, alpha=.40)
            ax.plot(x, np.median(ratios, axis=0), "_", color="#182c3f", ms=17, mew=2.8)
            max_ratio = max(max_ratio, ratios.max())
        else:
            ax.text(.5, .15, "Mean field starts within tolerance\nfor every test case.",
                    transform=ax.transAxes, ha="center", fontsize=9)
        ax.axhline(1, color="#506070", lw=1.1, ls="--")
        ax.set_xticks(x, ["Direct\nfit", "Cold\nNN", "Warm\nNN"])
        ax.set_xlim(-.22, len(x)-.78)
        ax.set_title(f"{n} spins   ·   {valid.sum()} paired cases", loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.15)
    for ax in axes[:2]:
        if max_ratio > 6:
            ax.set_yscale("symlog", linthresh=.15, linscale=.8)
            ticks = [0, .1, .3, 1, 3, 10, 30, 100, 300, 1000]
            ax.set_yticks([t for t in ticks if t <= 1.10*max_ratio])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.set_ylim(-.012 if max_ratio > 6 else -.04, 1.10*max_ratio)
    axes[0].set_ylabel(r"$t_{0.01}$ relative to mean field")
    axes[1].tick_params(axis="y", labelleft=False)

    ax = axes[2]
    y = np.arange(len(METHODS))[::-1]
    finite_times = []
    for n, times in by_size.items():
        med = np.array([np.median(times[k]) for k in METHODS])
        finite_times.extend(med)
        offset, marker = (.12, "o") if n == 4 else (-.12, "s")
        ax.scatter(med, y+offset, color=COLORS[n], marker=marker, s=35, label=f"{n} spins")
    if min(finite_times) > 0:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    elif max(finite_times) > 10:
        ax.set_xscale("symlog", linthresh=1)
    ax.set_yticks(y, METHODS.values())
    ax.set_ylim(-.55, len(METHODS)-.22)
    ax.set_xlabel(r"Median $t_{0.01}$ in CKG evolution time")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(axis="x", alpha=.18)
    ax.set_title("Convergence time by preparation", loc="left", fontweight="bold")
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#aeb6bf")
    fig.suptitle(r"Four-spin training and six-spin transfer at $\beta=1$", x=.005, ha="left",
                 fontsize=15, fontweight="bold")
    fig.supxlabel("Each line follows one Hamiltonian. Bars show median ratios. "
                  "Ratios below 1 indicate faster convergence than mean field.", fontsize=9)
    fig.savefig(out / "cold_size_transfer.png", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def make_report(out):
    """Write a plot and aggregates using the full-state 0.01 crossings."""
    out = Path(out)
    cases = [json.loads(p.read_text()) for p in sorted((out/"cases").glob("test_*.json"))]
    if {r["n"] for r in cases} != {4,6}:
        raise ValueError("Both cold test sizes are required")
    result = {"beta": 1.0, "epsilon_trace_distance": .01, "time_unit": "CKG model time",
              "paired_win_absolute_tolerance": 1e-7, "by_size": {}}
    by_size = {}
    for n in (4,6):
        group = sorted((r for r in cases if r["n"] == n), key=lambda r:r["seed"])
        if len(group) != 24 or len({r["seed"] for r in group}) != 24:
            raise ValueError(f"Expected 24 independent test Hamiltonians at {n} spins")
        if any(r.get("beta",1.0) != 1.0 for r in group):
            raise ValueError("Unexpected temperature among cold tests")
        times = {k:np.array([r["crossings"][k] for r in group], dtype=float) for k in METHODS}
        if any(not np.isfinite(t).all() or (t<0).any() for t in times.values()):
            raise ValueError(f"Missing or invalid crossing at {n} spins")
        pairs = [(m, "mean_field") for m in METHODS if m != "mean_field"]
        pairs.extend([("cold_nn","warm_nn"), ("cold_nn","constant"), ("cold_nn","optimized")])
        result["by_size"][str(n)] = {
            "n_cases": len(group),
            "median_times": {k:float(np.median(t)) for k,t in times.items()},
            "paired": {f"{a}_vs_{b}":_paired(times,a,b) for a,b in pairs},
        }
        by_size[n] = times
    _save_figure(out, by_size)
    (out/"aggregate.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result
