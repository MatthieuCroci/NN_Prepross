"""Show full-system distance curves and explicit times to a shared threshold.

Pure rendering utility: does not construct states, evolve dynamics or train.
The caller supplies a completed folder with protocol.json and curves.npz.
"""
from pathlib import Path
import hashlib
import json

import numpy as np


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder)
    protocol = json.loads((folder/"protocol.json").read_text())
    with np.load(folder/"curves.npz") as data:
        times = data["times"].copy()
        distances = data["trace_distances"].copy()
        hitting = data["hitting_times"].copy()
    n, epsilon = protocol["n"], protocol["epsilon"]
    if not np.isfinite(hitting).all() or distances.shape[0] != len(hitting):
        raise ValueError("Every preparation must have a verified threshold crossing")
    tick_step = 1. if hitting.max() <= 10 else 5.
    plot_end = min(float(times[-1]), float(tick_step*np.ceil(1.12*hitting.max()/tick_step)))
    mask = times <= plot_end
    shown_times, shown = times[mask], distances[:, mask]
    if not np.all(shown[:, -1] < epsilon):
        raise ValueError("The displayed horizon must show every state below threshold")
    colors = {"nn": "#0072B2", "zero": "#D55E00", "mixed": "#009E73", "random": "#66717D"}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, lower) = plt.subplots(2, 1, figsize=(10.6, 8.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3.5, 1.45], "hspace": .13})
    lo, median, hi = np.quantile(shown[3:], [.05, .5, .95], axis=0)
    ax.fill_between(shown_times, lo, hi, color=colors["random"], alpha=.18,
                    label="Random products: 5–95% range")
    ax.plot(shown_times, median, color=colors["random"], lw=1.8, label="Random products: median distance")
    ax.plot(shown_times, shown[1], color=colors["zero"], lw=2, label="All zero")
    ax.plot(shown_times, shown[2], color=colors["mixed"], lw=2, label="Maximally mixed")
    ax.plot(shown_times, shown[0], color=colors["nn"], lw=2.7, label="Current NN")
    ax.axhline(epsilon, color="#222222", lw=1.1, ls="--")
    ax.text(.015, epsilon*1.18, f"Common target: D = {epsilon:g}",
            transform=ax.get_yaxis_transform(), fontsize=10, va="bottom",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": .88, "pad": 2})
    for index, name in [(0, "nn"), (1, "zero"), (2, "mixed")]:
        ax.plot(hitting[index], epsilon, "o", color=colors[name], ms=6, zorder=5)
        ax.vlines(hitting[index], epsilon/4, epsilon, color=colors[name], ls=":", lw=1.2)
    ax.set(yscale="log", ylim=(epsilon/4, 1.1), xlim=(0, plot_end),
           ylabel=r"Global trace distance $\frac{1}{2}\|\rho(t)-\sigma_\beta\|_1$")
    ax.grid(alpha=.13, which="both")
    ax.legend(loc="upper right", fontsize=9, framealpha=.96)

    labels = ["Current NN", "Maximally mixed", "All zero", "Random products"]
    values = np.asarray([hitting[0], hitting[2], hitting[1], np.median(hitting[3:])])
    row_colors = [colors[x] for x in ["nn", "mixed", "zero", "random"]]
    positions = np.arange(4)[::-1]
    for y, value, color in zip(positions, values, row_colors):
        lower.hlines(y, 0, value, color=color, alpha=.30, lw=5)
        lower.plot(value, y, "o", color=color, ms=8, zorder=4)
        lower.annotate(f"{value:.3f}", (value, y), xytext=(7, 6),
                       textcoords="offset points", color=color, fontsize=11, fontweight="bold")
    random_q = np.quantile(hitting[3:], [.05, .95])
    lower.hlines(0, random_q[0], random_q[1], color=colors["random"], lw=3)
    # Fixed deterministic jitter only separates the individual measured times.
    lower.scatter(hitting[3:], .10*np.sin(np.arange(len(hitting)-3)*2.39996),
                  color=colors["random"], alpha=.32, s=10, zorder=2)
    lower.axvline(hitting[0], color=colors["nn"], ls=":", lw=1)
    lower.set(yticks=positions, yticklabels=labels, ylim=(-.5, 3.7),
              xlabel="Time (fixed per-site generator units)")
    lower.grid(axis="x", alpha=.15)
    lower.spines["left"].set_visible(False)
    lower.tick_params(axis="y", length=0)
    lower.set_title(f"Time to D ≤ {epsilon:g} — shorter is better", loc="left", fontsize=11, pad=8)

    p = protocol["parameters"]
    fig.suptitle(f"{n} qubit{'s' if n != 1 else ''}: time to a common accuracy target", fontsize=16, y=.975)
    fig.text(.5, .925, f"hx={p['hx']:g}, hz={p['hz_sites'][0]:g}, beta={p['beta']:g} · "
             f"frozen model · {len(hitting)-3} random product states", ha="center", fontsize=10)
    scope = "Full-system evolution; no patches or retraining."
    if n < 6:
        scope += f" n={n} is outside the model's training sizes."
    fig.text(.5, .035, scope+"\nRandom time marker: median crossing time; short thick line: 5–95% range.",
             ha="center", fontsize=9)
    fig.subplots_adjust(top=.875, bottom=.13, left=.17, right=.97)
    for suffix in ("png", "pdf"):
        fig.savefig(folder/f"n{n}_threshold_comparison.{suffix}", dpi=190)
    plt.close(fig)
    (folder/"plot_provenance.json").write_text(json.dumps({
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "curve_sha256": hashlib.sha256((folder/"curves.npz").read_bytes()).hexdigest(),
        "displayed_horizon": plot_end, "epsilon": epsilon,
        "all_states_below_threshold_at_display_end": True,
        "random_curve_statistic": "Pointwise median distance",
        "random_time_statistic": "Median of individual root-found hitting times; not the crossing of the median-distance curve",
    }, indent=2)+"\n")
