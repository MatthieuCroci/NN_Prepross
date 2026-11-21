"""Render saved full-system convergence curves; no physics is recalculated."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def render(folder, ymin=1e-3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder)
    protocol = json.loads((folder/"protocol.json").read_text())
    n, p = protocol["n"], protocol["parameters"]
    curve_hash = hashlib.sha256((folder/"curves.npz").read_bytes()).hexdigest()
    with np.load(folder/"curves.npz") as data:
        times, distances = data["times"], data["trace_distances"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 5.8))
    lo, median, hi = np.quantile(distances[3:], [.05, .5, .95], axis=0)
    ax.fill_between(times, lo, hi, color="#8E99A6", alpha=.28, label="Random product: 5–95% range")
    ax.plot(times, median, color="#626D79", lw=1.8, label="Random product: median")
    ax.plot(times, distances[1], color="#D55E00", lw=2.2, label="All zero")
    ax.plot(times, distances[2], color="#009E73", lw=2.2, label="Maximally mixed")
    ax.plot(times, distances[0], color="#0072B2", lw=2.6, label="Current NN")
    epsilon = protocol["epsilon"]
    ax.axhline(epsilon, color="black", ls=":", lw=1.2, label=f"Convergence threshold D={epsilon:g}")
    ax.set(yscale="log", xlim=(times[0], times[-1]), ylim=(ymin, 1.1),
           xlabel="Time (fixed per-site generator units)",
           ylabel=r"Global trace distance $D(\rho(t),\sigma_\beta)=\frac{1}{2}\|\rho(t)-\sigma_\beta\|_1$")
    ax.grid(alpha=.18, which="both")
    ax.legend(loc="upper right", frameon=True, framealpha=.95, fontsize=9)
    fig.suptitle(f"{n} qubits: full-system convergence with the current NN", fontsize=14, y=.98)
    fig.text(.5, .92, f"hx={p['hx']:g}, hz={p['hz_sites'][0]:g}, J={p['J']:g}, beta={p['beta']:g} · "
             f"{protocol['random_count']} random product preparations", ha="center", fontsize=10)
    size_note = "outside its training sizes" if n == 4 else "included in its training sizes"
    fig.text(.5, .035, f"Frozen mixed-size NN: n={n} is {size_note}. No patches and no retraining.\n"
             "Shading is variation among random initial states, not numerical uncertainty.", ha="center", fontsize=9)
    fig.subplots_adjust(top=.86, bottom=.19, left=.13, right=.97)
    for suffix in ("png", "pdf"):
        fig.savefig(folder/f"n{n}_global_convergence.{suffix}", dpi=190)
    plt.close(fig)
    assert hashlib.sha256((folder/"curves.npz").read_bytes()).hexdigest() == curve_hash
    (folder/"plot_provenance.json").write_text(json.dumps({"ymin": ymin, "epsilon": epsilon,
        "curve_sha256": curve_hash, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_changed": False}, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[4, 6], required=True)
    args = parser.parse_args()
    render(ROOT/f"results/mixed_nn_n{args.n}_convergence_v1")
