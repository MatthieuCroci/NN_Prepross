"""Plot exact trace-distance curves for the shared-angle shift experiment."""

from pathlib import Path

import numpy as np


STYLES = {
    "late_loss": ("Late-loss start", "#215D99", "-", 2.75),
    "shared_shift": ("Spectrum-free shared shift", "#AD4B17", (0, (4, 2.8)), 1.65),
    "exact_root": ("Exact-root oracle", "#227762", (0, (1.15, 2.0)), 1.1),
}
TARGETS = (1e-4, 1e-6)


def render(out: Path, cases: list[dict]) -> None:
    """Render the four cases with shared axes and optional oracle curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

    if len(cases) != 4:
        raise ValueError("The shared-shift figure requires four cases")
    horizon = max(float(case["times"][-1]) for case in cases)
    ink, muted, grid = "#162739", "#52647A", "#DCE4ED"
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10.4, 7.5))
    fig.suptitle("Does a shared angle shift improve convergence?", x=.116, y=.962,
                 ha="left", fontsize=21, fontweight="bold", color=ink)
    fig.text(.116, .897, "Exact full-chain Gaussian KMS evolution", fontsize=11.5, color=muted)
    fig.supxlabel("Lindbladian evolution time", y=.035, fontsize=11.5, color=ink)
    fig.supylabel(r"Trace distance to Gibbs $\frac{1}{2}\|\rho(t)-\sigma_\beta\|_1$",
                  x=.024, fontsize=11.5, color=ink)

    shown_methods = set()
    for ax, case in zip(axes.flat, cases):
        times = np.asarray(case["times"], dtype=float)
        if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError(f"Expected increasing times for {case['id']}")
        fields = np.asarray(case["hz_sites"], dtype=float)
        if np.allclose(fields, fields[0]):
            field_range = rf"h_z={fields[0]:.3g}"
        else:
            field_range = rf"h_{{z,i}}\in[{fields.min():.3g},{fields.max():.3g}]"
        title = case.get("label", case["id"].replace("_", " ").replace("-", " "))
        ax.set_title(title, loc="left", pad=23, fontsize=12, fontweight="bold", color=ink)
        ax.text(0, 1.032, rf"$n={case['n']}$   ·   $h_x={case['hx']:.3g}$   ·   ${field_range}$",
                transform=ax.transAxes, fontsize=10, color=muted)
        for target in TARGETS:
            ax.axhline(target, color="#758194", linestyle=":", linewidth=1.25, zorder=1)
        for method, (_, color, line, width) in STYLES.items():
            if method == "exact_root" and case["curves"].get(method) is None:
                continue
            distance = np.asarray(case["curves"][method], dtype=float)
            if distance.shape != times.shape or not np.isfinite(distance).all() or np.any(distance < 0):
                raise ValueError(f"Invalid trace distances for {case['id']} · {method}")
            shown_methods.add(method)
            ax.plot(times, np.ma.masked_less_equal(distance, 0), color=color, linestyle=line, linewidth=width)

        same_curve = np.allclose(case["curves"]["late_loss"], case["curves"]["shared_shift"],
                                 rtol=1e-9, atol=1e-12)
        if case.get("fallback") or same_curve:
            note = "Fallback · curves coincide" if case.get("fallback") and same_curve else (
                "Fallback used" if case.get("fallback") else "Blue and orange curves coincide"
            )
            ax.text(.96, .91, note, transform=ax.transAxes, ha="right", fontsize=8.5, color=muted,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.4, "alpha": .9})
        ax.set(yscale="log", xlim=(0, horizon), ylim=(1e-7, 1.08))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="both", which="major", color=grid, linewidth=.68)
        ax.tick_params(axis="both", which="both", labelsize=9.5, colors=muted)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)

    handles = [Line2D([], [], label=label, color=color, linestyle=line, linewidth=width)
               for key, (label, color, line, width) in STYLES.items() if key in shown_methods]
    handles.append(Line2D([], [], label=r"Targets $10^{-4}$ and $10^{-6}$",
                          color="#758194", linestyle=":", linewidth=1.25))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.109, .871), ncol=len(handles),
               fontsize=9.8, frameon=False, columnspacing=1.5, handlelength=2.8)
    fig.subplots_adjust(left=.116, right=.967, top=.747, bottom=.111, wspace=.105, hspace=.4)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"shared_shift_convergence.{extension}", dpi=220, facecolor="white")
    plt.close(fig)
