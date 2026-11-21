"""Render completed mixed-size results without changing scientific artifacts.

    python3 -m warmstart.mixed_nn.plot_results
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
LABELS = {"nn": "Mixed NN", "legacy_nn": "Six-spin NN", "rbf": "Same-size RBF",
          "patch_teacher": "Patch optimizer", "shared_angle": "Shared angle",
          "field_aligned": "Field alignment"}
COLORS = {"nn": "#0072B2", "legacy_nn": "#CC79A7", "rbf": "#E69F00",
          "patch_teacher": "#009E73", "shared_angle": "#D55E00"}


def render():
    result = ROOT / "results/mixed_nn_v1"
    run = ROOT / "runs/mixed_nn_v1"
    summary = json.loads((result / "summary.json").read_text())
    training = json.loads((run / "summary.json").read_text())
    if summary["status"] != "completed" or training["status"] != "completed":
        raise ValueError("Both training and evaluation must be complete")
    sizes = sorted(map(int, summary["reward_by_size"]))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)
    ax = axes[0, 0]
    for row in training["seeds"]:
        checks = json.loads((run / f"seed_{row['seed']}" / "validation_checks.json").read_text())
        ax.plot([x["global_epoch"] for x in checks],
                [x["validation"]["equal_size_mean_normalized_reward"] for x in checks],
                "o-", markersize=3, label=f"Seed {row['seed']}")
    selected = training["selected"]
    ax.scatter([selected["global_epoch"]],
               [selected["validation_summary"]["equal_size_mean_normalized_reward"]],
               marker="*", s=150, color="black", zorder=5, label="Selected")
    ax.axvline(200, color="grey", linestyle=":", linewidth=1)
    ax.set(xlabel="Completed epochs (physics training after 200)", ylabel="Mean normalized validation loss",
           title="Checkpoint selection uses validation only", yscale="log")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for method in COLORS:
        values = [summary["reward_by_size"][str(n)]["methods"][method]["reward_over_field"]["mean"] for n in sizes]
        ax.plot(sizes, values, "o-", label=LABELS[method], color=COLORS[method], markersize=4)
    ax.axhline(1, color="grey", linestyle=":", linewidth=1)
    ax.set(xlabel="Spins", ylabel="Mean test Q / field-alignment Q", title="3/4 observable loss (lower is better)",
           yscale="log", xticks=sizes)
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    cases = [json.loads(path.read_text()) for path in sorted((result / "records").glob("test_n20_*.json"))
             if not path.name.endswith(".manifest.json")]
    field = np.asarray([row["rewards"]["field_aligned"] for row in cases])
    x = np.asarray([row["rewards"]["rbf"] for row in cases]) / field
    y = np.asarray([row["rewards"]["nn"] for row in cases]) / field
    ax.scatter(x, y, color=COLORS["nn"], s=30)
    lo, hi = min(x.min(), y.min()) * .8, max(x.max(), y.max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="Same-size RBF: Q / field Q", ylabel="Mixed NN: Q / field Q",
           xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           title=f"Twenty spins: {len(cases)} held-out Hamiltonians")
    ax.text(.04, .94, "Below diagonal: lower NN loss", transform=ax.transAxes, va="top", fontsize=9)
    ax = axes[1, 1]
    controls = ["patch_teacher", "shared_angle", "rbf", "field_aligned"]
    positions = np.arange(len(controls))
    for offset, n in ((-.17, "6"), (.17, "8")):
        values = [summary["actual_time_by_size"][n]["paired_nn_time"][m]["mean_ratio_first_over_second"] for m in controls]
        ax.bar(positions + offset, values, width=.32, label=f"n={n} (8 cases)")
    ax.axhline(1, color="grey", linestyle="--", linewidth=1)
    ax.set(xticks=positions, xticklabels=[LABELS[m] for m in controls],
           ylabel="Mean per-case time(NN) / time(control)",
           title="Full-system trace-distance hitting times")
    ax.tick_params(axis="x", labelrotation=12)
    ax.legend(fontsize=8)
    fig.suptitle("Mixed-size initialization at beta=0.75 — reward accuracy is not a large-n convergence certificate", fontsize=12)
    folder = result / "figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"mixed_size_results.{suffix}", dpi=170)
    plt.close(fig)
    return folder / "mixed_size_results.png"


if __name__ == "__main__":
    print(render())
