"""Render the chain-size and temperature sweeps from stored patch results."""

from pathlib import Path
from textwrap import fill

import numpy as np


STYLES = {
    "nn": ("NN product state", "#1765A8", "-", "o"),
    "zero": ("All zero", "#AC501D", "--", "s"),
    "mixed": ("Maximally mixed", "#167B65", "-.", "D"),
}
INK, MUTED, GRID = "#162739", "#52647A", "#DCE4ED"


def _grid(values, label):
    grid = np.asarray(values, dtype=float)
    if grid.ndim != 1 or grid.size < 1 or not np.isfinite(grid).all() or not np.all(np.diff(grid) > 0):
        raise ValueError(f"{label} must be a finite increasing grid")
    return grid


def _series(values, x, label, *, allow_missing=False):
    series = np.asarray(values, dtype=float)
    invalid = np.isinf(series) if allow_missing else ~np.isfinite(series)
    if series.shape != x.shape or invalid.any() or (series < 0).any():
        raise ValueError(f"{label} must have one nonnegative value per grid point")
    return series


def _figure(plt, title, subtitle, xlabel, ylabel, note):
    fig, ax = plt.subplots(figsize=(9.3, 5.55))
    fig.suptitle(title, x=.121, y=.951, ha="left", fontsize=21, fontweight="bold", color=INK)
    fig.text(.121, .859, subtitle, fontsize=11.2, color=MUTED)
    fig.subplots_adjust(left=.121, right=.966, top=.724, bottom=.19)
    ax.set_xlabel(xlabel, fontsize=11.5, color=INK)
    ax.set_ylabel(ylabel, fontsize=11.5, color=INK)
    ax.grid(which="major", color=GRID, linewidth=.75)
    ax.tick_params(which="both", colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    if note:
        fig.text(.121, .045, fill(note, width=110), va="center", fontsize=9, color=MUTED)
    return fig, ax


def _save(plt, fig, out, stem):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{stem}.{extension}", dpi=220, facecolor="white")
    plt.close(fig)


def _plot_size(plt, Line2D, out, sweep):
    from matplotlib.ticker import MaxNLocator

    x = _grid(sweep["sizes"], "Chain sizes")
    horizons = _series(sweep["horizons"], x, "Patch horizons")
    threshold = float(sweep["threshold"])
    times = {key: _series(sweep["times"][key], x, f"{key} crossing times", allow_missing=True)
             for key in STYLES}
    fits = sweep.get("fits", {})
    short_chain_sweep = x[0] >= 2 and x[-1] <= 20
    use_log = not fits and not short_chain_sweep and x[-1] >= 5 * x[0]
    tn = sweep.get("tn_reference")
    ranges = sweep.get("ranges", {})
    metric = sweep.get("metric", "local RMS")
    dynamics = sweep.get("dynamics_label", "Buffered-patch dynamics")
    subtitle = f"{dynamics} · sustained {metric} ≤ {threshold:.3g}"
    if sweep.get("beta") is not None:
        subtitle += rf" · $\beta={sweep['beta']:g}$"
    fig, ax = _figure(plt, "Time to a fixed local accuracy", sweep.get("subtitle", subtitle),
                      "Number of qubits, n" + (" (log scale)" if use_log else ""),
                      "Lindbladian evolution time", sweep.get("plot_note"))
    has_censoring, has_ranges = False, False
    handles = []
    for method, (label, color, line, marker) in STYLES.items():
        crossing = times[method]
        weight = 2.4 if method == "nn" else 1.8
        main, = ax.plot(x, crossing, marker=marker, color=color, linestyle="none" if fits else line,
                        label=label, linewidth=weight, markersize=5.4, zorder=4)
        fit = fits.get(method)
        if fit:
            fit_x = _grid(fit["x"], f"{method} fit sizes")
            fit_y = _series(fit["y"], fit_x, f"{method} fitted times")
            ax.plot(fit_x, fit_y, color=color, linestyle=line, linewidth=weight, zorder=3)
            fit_name = fit.get("label")
            legend_label = f"{label} · {fit_name}" if fit_name else label
            handles.append(Line2D([], [], label=legend_label, color=color, marker=marker,
                                  linestyle=line, linewidth=weight, markersize=5.4))
        else:
            handles.append(main)
        censored = np.isnan(crossing)
        if censored.any():
            has_censoring = True
            ax.scatter(x[censored], horizons[censored], marker="^", color=color,
                       s=62, linewidth=1.0, edgecolors="white", clip_on=False, zorder=6)
        if method in ranges:
            lo = _series(ranges[method]["lower"], x, f"{method} lower range", allow_missing=True)
            hi = _series(ranges[method]["upper"], x, f"{method} upper range", allow_missing=True)
            finite = np.isfinite(lo) & np.isfinite(hi)
            has_ranges |= bool(finite.any())
            ax.vlines(x[finite], lo[finite], hi[finite], color=color, alpha=.31, linewidth=5, zorder=3)

    if tn:
        tn_x = _grid(tn["sizes"], "Full-chain reference sizes")
        tn_horizons = _series(tn["horizons"], tn_x, "Full-chain reference horizons")
        for method, (_, color, _, _) in STYLES.items():
            crossing = _series(tn["times"][method], tn_x, f"{method} reference times", allow_missing=True)
            finite = np.isfinite(crossing)
            ax.scatter(tn_x[finite], crossing[finite], facecolors="none", edgecolors=color,
                       marker="o", s=76, linewidth=1.45, zorder=5)
            if (~finite).any():
                has_censoring = True
                ax.scatter(tn_x[~finite], tn_horizons[~finite], facecolors="none", edgecolors=color,
                           marker="^", s=82, linewidth=1.45, clip_on=False, zorder=7)
        both_baselines = np.array([a is None and b is None
                                   for a, b in zip(tn["times"]["zero"], tn["times"]["mixed"])])
        for n_ref, horizon in zip(tn_x[both_baselines], tn_horizons[both_baselines]):
            offset = (-6, 10) if n_ref == x[-1] else (0, 10)
            alignment = "right" if n_ref == x[-1] else "center"
            ax.annotate(f"Both baselines >{horizon:g}", (n_ref, horizon), xytext=offset,
                        textcoords="offset points", ha=alignment, color=MUTED, fontsize=8.5)
        handles.append(Line2D([], [], label="Full-chain TN", linestyle="none", marker="o",
                              markerfacecolor="none", markeredgecolor=MUTED, markeredgewidth=1.4))
    if has_censoring:
        handles.append(Line2D([], [], label="Target unobserved by marker time", linestyle="none",
                              marker="^", color=MUTED, markersize=6.6))
    if has_ranges:
        handles.append(Line2D([], [], label=sweep.get("range_label", "Patch-width sensitivity"),
                              linewidth=5, alpha=.38, color=MUTED))
    if fits:
        handles.append(Line2D([], [], label=sweep.get("fit_label", "Lines show fitted trends"),
                              linewidth=1.5, color=MUTED))
    if use_log:
        ax.set_xscale("log")
        ax.minorticks_off()
    if x.size <= 10 or use_log:
        ax.set_xticks(x, [f"{size:g}" for size in x])
    elif short_chain_sweep:
        ticks = np.unique(np.r_[x[0], np.arange(2, 21, 2), x[-1]])
        ax.set_xticks(ticks[(x[0] <= ticks) & (ticks <= x[-1])])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.set_ylim(bottom=0)
    if len(handles) > 6:
        fig.subplots_adjust(top=.685)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.115, .836),
               ncol=3, columnspacing=1.7, fontsize=9.3, frameon=False)
    _save(plt, fig, out, "patch_convergence_vs_n")


def _plot_beta(plt, Line2D, out, sweep):
    from matplotlib.ticker import MaxNLocator

    x = _grid(sweep["betas"], "Inverse temperatures")
    tried = {key: _series(sweep["errors"][key], x, f"{key} RMS errors") for key in STYLES}
    training_beta = float(sweep["training_beta"])
    time = float(sweep["time"])
    subtitle = rf"$n={sweep['n']}$ and $t={time:g}$ · same NN angles at every $\beta$"
    if sweep.get("metric"):
        subtitle += f" · {sweep['metric']}"
    fig, ax = _figure(plt, "Local error across temperatures", subtitle,
                      r"Inverse temperature, $\beta$", "Local-observable RMS error", sweep.get("plot_note"))
    ranges = sweep.get("ranges", {})
    for method, (label, color, line, marker) in STYLES.items():
        if method in ranges:
            lo = _series(ranges[method]["lower"], x, f"{method} lower range", allow_missing=True)
            hi = _series(ranges[method]["upper"], x, f"{method} upper range", allow_missing=True)
            ax.fill_between(x, lo, hi, color=color, alpha=.16, linewidth=0)
        ax.plot(x, tried[method], marker=marker, color=color, linestyle=line,
                linewidth=2.4 if method == "nn" else 1.8, markersize=5.4, label=label)
    ax.axvline(training_beta, color=MUTED, linestyle=":", linewidth=1.45, zorder=1)
    ax.annotate(rf"Training $\beta={training_beta:g}$", (training_beta, .96),
                xycoords=ax.get_xaxis_transform(), xytext=(6, 0), textcoords="offset points",
                va="top", color=MUTED, fontsize=9.5, backgroundcolor="white")
    span = x[-1]-x[0]
    if x.size > 9 or (x.size > 1 and np.diff(x).min() < span / 18):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=(1, 2, 2.5, 5, 10)))
    else:
        ax.set_xticks(x, [f"{beta:.3g}" for beta in x])
    ax.set_ylim(bottom=0)
    handles, _ = ax.get_legend_handles_labels()
    if ranges:
        from matplotlib.patches import Patch

        handles.append(Patch(label=sweep.get("range_label", "Patch-width sensitivity"),
                             color=MUTED, alpha=.16, linewidth=0))
    tn = sweep.get("tn_reference")
    if tn:
        for method, (_, color, _, _) in STYLES.items():
            tn_error = _series([tn["errors"][method]], np.array([tn["beta"]]), f"{method} TN error")[0]
            ax.scatter(tn["beta"], tn_error, facecolors="none", edgecolors=color,
                       marker="o", s=76, linewidth=1.45, zorder=5)
        handles.append(Line2D([], [], label="Full-chain TN", linestyle="none", marker="o",
                              markerfacecolor="none", markeredgecolor=MUTED, markeredgewidth=1.4))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.115, .836),
               ncol=min(3, len(handles)), columnspacing=1.7, fontsize=9.3, frameon=False)
    _save(plt, fig, out, "patch_error_vs_beta")


def render(out: Path, summary: dict) -> None:
    """Write the two figures from size_sweep and beta_sweep result dictionaries."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _plot_size(plt, Line2D, out, summary["size_sweep"])
    _plot_beta(plt, Line2D, out, summary["beta_sweep"])
