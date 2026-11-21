"""Plot full-chain trace distances from the direct rotation experiment."""

from pathlib import Path

import numpy as np


STYLES = {
    "theta_t4": (r"$\theta$ only, $t=4$ objective", "#215D99", "-", 2.15),
    "theta_late": (r"$\theta$ only, late-time objective", "#18775F", "--", 2.45),
    "theta_phi_late": (r"$\theta$ and $\phi$, late-time objective", "#AB4C19", "-.", 1.85),
}
TARGETS = (1e-3, 1e-4, 1e-6)


def render(out: Path, cases: list[dict]) -> None:
    """Render two cases at each size with common time and distance axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

    def fields_vary(case):
        fields = np.asarray(case["hz_sites"], dtype=float)
        return not np.allclose(fields, fields[0])

    if sorted(case["n"] for case in cases) != [6, 6, 8, 8]:
        raise ValueError("The figure requires two six-qubit and two eight-qubit cases")
    cases = sorted(cases, key=lambda case: (case["n"], fields_vary(case), case["id"]))
    ink, muted, grid = "#162739", "#52647A", "#DCE4ED"
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10.6, 7.4))
    fig.suptitle("Exact convergence from optimized product states", x=.108, ha="left",
                 y=.961, fontsize=21, fontweight="bold", color=ink)
    fig.text(.108, .893, "Full-chain Gaussian KMS evolution", ha="left", fontsize=11.5, color=muted)
    fig.supxlabel("Lindbladian evolution time", y=.035, fontsize=11.5, color=ink)
    fig.supylabel(r"Trace distance to Gibbs $\frac{1}{2}\|\rho(t)-\sigma_\beta\|_1$",
                  x=.022, fontsize=11.5, color=ink)

    last_sample = max(float(case["times"][-1]) for case in cases)
    crossings = [next((t for t, error in zip(case["times"], case["curves"][method])
                       if error <= TARGETS[-1]), case["times"][-1])
                 for case in cases for method in STYLES]
    horizon = min(last_sample, max(crossings) + 2.)
    for index, (ax, case) in enumerate(zip(axes.flat, cases)):
        times = np.asarray(case["times"], dtype=float)
        if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
            raise ValueError(f"Expected increasing times for {case['id']}")
        fields = np.asarray(case["hz_sites"], dtype=float)
        field_range = (rf"h_{{z,i}}\in[{fields.min():g},{fields.max():g}]" if fields_vary(case)
                       else rf"h_z={fields[0]:g}")
        field_name = "Site-dependent fields" if fields_vary(case) else "Uniform fields"
        ax.set_title(f"{case['n']} qubits · {field_name}", loc="left", pad=23,
                     fontsize=12, fontweight="bold", color=ink)
        ax.text(0, 1.032, rf"$h_x={case['hx']:g}$   ·   ${field_range}$", transform=ax.transAxes,
                fontsize=10, color=muted)
        for target in TARGETS:
            ax.axhline(target, color="#687687", linestyle=":", linewidth=1.15, zorder=1)
        for method, (label, color, line, weight) in STYLES.items():
            distance = np.asarray(case["curves"][method], dtype=float)
            if distance.shape != times.shape or not np.isfinite(distance).all() or np.any(distance < 0):
                raise ValueError(f"Invalid trace distances for {case['id']} · {method}")
            # Keep an exact zero in the source data and mask it only on the logarithmic axis.
            ax.plot(times, np.ma.masked_less_equal(distance, 0), color=color, linestyle=line,
                    linewidth=weight, label=label)
        if index == 1:
            ax.annotate("Accuracy targets", (.955, TARGETS[0]), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
                        fontsize=8.3, color=muted, backgroundcolor="white")
        ax.set_yscale("log")
        ax.set_xlim(0, horizon)
        ax.set_ylim(TARGETS[-1] / 3, 1.08)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(axis="both", which="major", color=grid, linewidth=.68)
        ax.tick_params(axis="both", which="both", labelsize=9.5, colors=muted)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.101, .869), ncol=3,
               fontsize=10, frameon=False, columnspacing=1.75, handlelength=2.9)
    fig.subplots_adjust(left=.108, right=.968, top=.742, bottom=.112, wspace=.10, hspace=.42)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"late_angle_convergence.{extension}", dpi=220, facecolor="white")
    plt.close(fig)
