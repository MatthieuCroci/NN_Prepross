"""Render the tensor-network relaxation benchmark from computed data."""

from pathlib import Path
import textwrap

import numpy as np


def render(out: Path, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    parameters = summary["parameters"]
    n = parameters["n"]
    styles = {
        "nn": ("NN product state", "#1765A8", "-", "o"),
        "zero": (rf"All zero $|0\rangle^{{\otimes {n}}}$", "#AC501D", "--", "s"),
        "mixed": ("Maximally mixed", "#167B65", "-.", "D"),
    }
    times = np.asarray(summary["times"], dtype=float)
    curves = {method: np.asarray(summary["curves"][method], dtype=float) for method in styles}
    threshold = float(summary["threshold"])
    hitting_times = summary["hitting_times"]
    bands = summary.get("reference_bands", {})
    if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Plot times must be one-dimensional and strictly increasing")
    if any(error.shape != times.shape or not np.isfinite(error).all() or np.any(error < 0)
           for error in curves.values()):
        raise ValueError("Each curve must contain a nonnegative finite error at every plotted time")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("The threshold must be finite and positive")

    horizon = times[-1]
    largest_error = max(threshold, *(error.max() for error in curves.values()))
    smallest_error = min(threshold, *(error.min() for error in curves.values()))
    fig, (ax, crossings) = plt.subplots(
        2, 1, sharex=True, figsize=(9.7, 6.9),
        gridspec_kw={"height_ratios": [3.4, 1.35], "hspace": 0.29},
    )
    ink, muted, grid = "#162739", "#52647A", "#DCE4ED"
    hz_sites = np.asarray(parameters["hz_sites"], dtype=float)
    if np.allclose(hz_sites, hz_sites.flat[0]):
        hz_description = rf"h_z={hz_sites.flat[0]:.3g}"
    else:
        hz_description = rf"h_{{z,i}}\in[{hz_sites.min():.3g},{hz_sites.max():.3g}]"
    fig.suptitle(f"Quantum Ising relaxation at {n} qubits", x=0.24, y=0.962, ha="left",
                 fontsize=21, fontweight="bold", color=ink)
    fig.text(0.24, 0.896,
             rf"Full-chain tensor network  ·  $J={parameters['J']:.3g}$  "
             rf"·  $\beta={parameters['beta']:.3g}$  ·  $h_x={parameters['hx']:.3g}$  "
             rf"·   ${hz_description}$",
             fontsize=10.75, color=muted)
    for method, (label, color, line, marker) in styles.items():
        if method in bands:
            band = bands[method]
            ax.fill_between(times, band["lower"], band["upper"], color=color, alpha=0.15,
                            linewidth=0)
        ax.plot(times, curves[method], color=color, linestyle=line, label=label,
                linewidth=2.55 if method == "nn" else 2.15)
        crossing = hitting_times[method]
        if crossing is not None:
            if not times[0] <= crossing <= horizon:
                raise ValueError(f"Threshold time for {method} lies outside the plotted time grid")
            ax.plot(crossing, threshold, marker=marker, color=color, markeredgecolor="white",
                    markeredgewidth=0.9, markersize=7.5, zorder=6, clip_on=False)
    ax.axhline(threshold, color=muted, linewidth=1.1, linestyle=":", zorder=1)
    ax.annotate(f"Target  {threshold:g}", (0.37, threshold), xycoords=("axes fraction", "data"),
                xytext=(0, 5), textcoords="offset points", fontsize=9.5, color=muted,
                backgroundcolor="white")
    ax.set_ylabel(summary.get("definition", "Local-observable RMS error"), fontsize=11, color=ink)
    if smallest_error > 0 and largest_error / smallest_error > 8:
        ax.set_yscale("log")
    elif largest_error / threshold > 8:
        ax.set_yscale("symlog", linthresh=threshold / 4)
        ax.set_ylim(bottom=0)
    else:
        ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", frameon=True, edgecolor="none", framealpha=0.9, fontsize=9.5)

    positions = range(len(styles) - 1, -1, -1)
    for position, (method, (_, color, _, marker)) in zip(positions, styles.items()):
        crossing = hitting_times[method]
        end = horizon if crossing is None else crossing
        crossings.hlines(position, times[0], end, color=color, linewidth=4.3, alpha=0.35)
        if crossing is None:
            crossings.plot(end, position, marker=">", color=color, markersize=7)
            annotation, offset, alignment = f"Not reached by {horizon:g}", (-10, 7), "right"
        else:
            crossings.plot(end, position, marker=marker, color=color, markersize=7, clip_on=False)
            annotation = f"{crossing:.2f}"
            offset, alignment = ((-8, 7), "right") if crossing > 0.85 * horizon else ((8, 7), "left")
        crossings.annotate(annotation, (end, position), xytext=offset, textcoords="offset points",
                           ha=alignment, color=color, fontsize=10, fontweight="bold")
    crossings.set(yticks=list(positions), yticklabels=[style[0] for style in styles.values()],
                  ylim=(-0.65, 2.6))
    crossings.set_title(summary.get("threshold_label", f"Time to local RMS error ≤ {threshold:g}"),
                        loc="left", color=ink, fontsize=11, fontweight="bold", pad=8)
    crossings.set_xlabel(summary.get("time_label", "Lindbladian evolution time"), color=ink, fontsize=11)
    crossings.set_xlim(times[0], horizon + 0.025 * (horizon - times[0]))
    crossings.xaxis.set_major_locator(MaxNLocator(nbins=7))
    crossings.tick_params(axis="y", length=0, pad=8)
    crossings.spines["left"].set_visible(False)
    ax.grid(axis="y", which="major", color=grid, linewidth=0.7)
    crossings.grid(axis="x", color=grid, linewidth=0.7)
    for axes in (ax, crossings):
        for side in ("top", "right"):
            axes.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(grid)
        axes.tick_params(colors=muted, labelsize=10)
        axes.set_axisbelow(True)
    note = summary.get("plot_note", "Error is measured against the tensor-network Gibbs reference.")
    fig.text(0.24, 0.051, textwrap.fill(note, width=95), va="center", fontsize=9, color=muted)
    fig.subplots_adjust(left=0.24, right=0.96, top=0.84, bottom=0.148)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"n{n}_tn_convergence.{extension}", dpi=220, facecolor="white")
    plt.close(fig)
