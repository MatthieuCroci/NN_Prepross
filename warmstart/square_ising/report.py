"""Summaries from exact trace-distance crossings written by the square Ising driver."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np


_METHODS = (
    ("nn", "Frozen NN"), ("mean_field", "Mean field"), ("balanced_ordered", "Fair up/down"),
    ("mixed", "Fully mixed"), ("all_up", "All up"),
)
_COLORS = {2: "#2464a7", 3: "#ab4e30"}
_LATTICES = (2, 3)
_TEMPS = (0.25, 1.0)


def _read(out, split):
    return [json.loads(p.read_text()) for p in sorted((out / "cases").glob(split + "_*.json"))]


def _group(cases, cols, beta):
    return sorted((c for c in cases if c["cols"] == cols and c["beta"] == beta),
                  key=lambda c: c["seed"])


def _summary(group, method):
    times = {key: [c["crossings"][key] for c in group] for key in group[0]["crossings"]}
    t, mf = np.array(times[method]), np.array(times["mean_field"])
    positive = mf > 0
    ratio = t[positive] / mf[positive]
    return {
        "group_size": len(group),
        "median_times": {key: float(np.median(v)) for key, v in times.items()},
        "comparison_method": method,
        "strict_wins_vs_mean_field": int(np.count_nonzero(t < mf - 1e-7)),
        "median_paired_percent_reduction_vs_mean_field": (
            float(np.median(100 * (1 - ratio))) if ratio.size else None),
        "paired_cases_with_positive_mean_field_time": int(ratio.size),
    }


def _axes_style(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#adb7bf")
    ax.tick_params(which="both", length=3, color="#81909c")


def _save(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", facecolor="white", pad_inches=0.16)
    plt.close(fig)


def _pilot_figure(out, cases):
    fig, ax = plt.subplots(figsize=(6.3, 3.65), layout="constrained")
    for cols, offset in zip(_LATTICES, (-0.065, 0.065)):
        group = _group(cases, cols, 1.0)
        xs = np.array([0.0, 1.0]) + offset
        times = np.array([[c["crossings"][k] for k in ("mean_field", "optimized")]
                          for c in group])
        for pair in times:
            ax.plot(xs, pair, "o-", color=_COLORS[cols], alpha=.52, markersize=4, lw=1.2)
        ax.plot(xs, np.median(times, axis=0), "_", ms=17, mew=2.7, color=_COLORS[cols],
                label=f"2 × {cols}")
    if all(c["crossings"][k] > 0 for c in cases for k in ("mean_field", "optimized")):
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xticks([0, 1], ["Phase-balanced mean field", "Direct optimization"])
    ax.set_xlim(-.3, 1.3)
    ax.set_ylabel(r"$t_{0.01}$   (CKG evolution time)")
    ax.set_title(r"Cold pilot   ·   $\beta=1$", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.17, which="both")
    ax.legend(title="Median", frameon=False, loc="upper right")
    _axes_style(ax)
    _save(fig, out / "cold_direct_pilot.png")


def _frozen_figure(out, cases):
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.8),
                             gridspec_kw={"width_ratios": [1, 1, 1.75]},
                             layout="constrained")
    extrema = []
    for ax, cols in zip(axes[:2], _LATTICES):
        groups = [_group(cases, cols, b) for b in _TEMPS]
        if [c["seed"] for c in groups[0]] != [c["seed"] for c in groups[1]]:
            raise ValueError("Temperature pairs do not match by Hamiltonian seed")
        ratios = np.array([[c["crossings"]["nn"] / c["crossings"]["mean_field"]
                            if c["crossings"]["mean_field"] > 0 else np.nan
                            for c in pair] for pair in zip(*groups)])
        if not np.any(np.isfinite(ratios), axis=0).all():
            raise ValueError("All mean-field times vanish in a temperature group")
        extrema.extend(ratios[np.isfinite(ratios)])
        for row in ratios:
            ax.plot([0, 1], row, "o-", color=_COLORS[cols], alpha=.48, lw=1,
                    markersize=3.5, clip_on=False)
        ax.plot([0, 1], np.nanmedian(ratios, axis=0), "_", color="#172d43", ms=16, mew=2.6)
        ax.axhline(1, color="#45515a", ls="--", lw=1.05, zorder=-1)
        ax.set_xticks([0, 1], [r"$\beta=0.25$", r"$\beta=1$"])
        ax.set_xlim(-.20, 1.20)
        ax.set_title(f"2 × {cols} lattice", loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=.14)
        _axes_style(ax)
    low, high = min(min(extrema), 1.), max(max(extrema), 1.)
    for ax in axes[:2]:
        if low > 0 and high / low > 12:
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.set_ylim(low / 1.3, high * 1.3)
        else:
            pad = max(high - low, 0.15) * 0.13
            ax.set_ylim(max(0., low-pad), high+pad)
    axes[0].set_ylabel(r"$t_{0.01}^{\mathrm{NN}}\,/\,t_{0.01}^{\mathrm{mean\ field}}$")
    axes[0].set_xlabel("Below 1 favors NN", fontsize=9, color="#475b69")
    axes[1].tick_params(axis="y", which="both", labelleft=False)

    ax = axes[2]
    ys = np.arange(len(_METHODS))[::-1]
    for cols, off, marker in ((2, .095, "o"), (3, -.095, "s")):
        group = _group(cases, cols, 1.0)
        medians = [np.median([c["crossings"][key] for c in group]) for key, _ in _METHODS]
        ax.plot(medians, ys + off, marker=marker, ls="none", markersize=6.5,
                color=_COLORS[cols], label=f"2 × {cols}")
    if all(c["crossings"][k] > 0 for c in cases if c["beta"] == 1 for k, _ in _METHODS):
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_yticks(ys, [label for _, label in _METHODS])
    ax.set_ylim(-.5, max(ys) + .55)
    ax.set_xlabel(r"Median $t_{0.01}$   (CKG evolution time)")
    ax.set_title(r"Absolute times at $\beta=1$", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.18)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    _axes_style(ax)
    fig.suptitle("Frozen warm starts on unseen Ising Hamiltonians", x=.008,
                 ha="left", fontsize=14, fontweight="bold")
    fig.supxlabel("Left panels pair each Hamiltonian across temperatures. Dark bars mark medians. "
                  "All crossings use full-state trace distance 0.01.", fontsize=9, color="#364857")
    _save(fig, out / "frozen_transfer.png")


def make_report(out):
    out = Path(out)
    pilot = _read(out, "pilot")
    test = _read(out, "test")
    data = {"epsilon_trace_distance": 0.01, "time_unit": "CKG model time with X,Y,Z / sqrt(3) per site",
            "pilot": {}, "test": {}}
    for cols in _LATTICES:
        group = _group(pilot, cols, 1.0)
        if len(group) != 3:
            raise ValueError(f"Expected three cold pilot cases on 2 × {cols}")
        data["pilot"][f"2x{cols}"] = _summary(group, "optimized")
    _pilot_figure(out, pilot)
    if test:
        for cols in _LATTICES:
            for beta in _TEMPS:
                group = _group(test, cols, beta)
                if len({c["seed"] for c in group}) != 8 or len(group) != 8:
                    raise ValueError(f"Expected eight frozen tests on 2 × {cols} at beta={beta}")
                data["test"][f"2x{cols}_beta{beta:g}"] = _summary(group, "nn")
        _frozen_figure(out, test)
    dest = out / "aggregate.json"
    dest.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Saved {dest}", flush=True)
    return data
