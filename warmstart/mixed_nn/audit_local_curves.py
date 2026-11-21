"""Audit saved n20 curves and plot relative decay; no dynamics or retraining.

    python3 -m warmstart.mixed_nn.audit_local_curves
"""
from pathlib import Path
import json

import numpy as np

from .local_curves import ROOT, OUT, IDS, TIMES, RANDOM_COUNT, sha


def main():
    summary = json.loads((OUT/"summary.json").read_text())
    protocol = json.loads((OUT/"protocol.json").read_text())
    assert summary["status"] == "completed"
    assert protocol["source_sha256"] == sha(ROOT/"warmstart/mixed_nn/local_curves.py")
    assert protocol["checkpoint_sha256"] == sha(ROOT/"runs/mixed_nn_v1/selected.pt")
    for filename, digest in summary["case_artifacts"].items():
        assert sha(OUT/filename) == digest
    rows, relative_curves = [], []
    for case in IDS:
        report = json.loads((OUT/f"{case}.json").read_text())
        with np.load(OUT/f"{case}.npz") as data, np.load(ROOT/f"results/mixed_nn_v1/records/{case}.npz") as frozen:
            assert np.array_equal(data["times"], TIMES)
            assert data["moments"].shape == (67, 33, 231)
            assert np.array_equal(data["thermal_target"], frozen["patch_target"])
            rms = np.sqrt(np.mean((data["moments"]-data["thermal_target"])**2, axis=-1))
            np.testing.assert_allclose(rms, data["rms"], rtol=1e-14, atol=1e-15)
            index = int(np.flatnonzero(TIMES == 4.)[0])
            t4_errors = [float(np.max(np.abs(data["moments"][a, index]-frozen["patch_features"][b])))
                         for a, b in ((0, 0), (1, 7))]
            assert max(t4_errors) < 1e-8
            delta = data["theta"][0]-frozen["theta"][0]
            assert np.max(np.abs(np.arctan2(np.sin(delta), np.cos(delta)))) < 1e-12
            relative = rms/rms[:, :1]
            relative_curves.append(relative)
            fractions = [int(np.sum(rms[0, t] < rms[2:-1, t])) for t in (index, -1)]
            relative_counts = [int(np.sum(relative[0, t] < relative[2:-1, t])) for t in (index, -1)]
            brackets = report["sampled_sustained_threshold_brackets"]
            inversion = {}
            for label, state_index in (("zero", 1), ("mixed", -1)):
                below = np.flatnonzero(rms[0] < rms[state_index])
                first = int(below[0]) if len(below) else None
                inversion[label] = {"nn_initially_worse": bool(rms[0, 0] > rms[state_index, 0]),
                    "first_sampled_overtaking_bracket": None if first is None else
                        [float(TIMES[max(0, first-1)]), float(TIMES[first])],
                    "stays_better_at_later_samples": bool(first is not None and
                        np.all(rms[0, first:] < rms[state_index, first:]))}
            rows.append({"id": case, "frozen_t4_max_feature_error": max(t4_errors),
                "initial_rms": {"nn": float(rms[0, 0]), "zero": float(rms[1, 0]),
                    "mixed": float(rms[-1, 0]), "random_median": float(np.median(rms[2:-1, 0]))},
                "local_relaxation_order_inversion": inversion,
                "nn_beats_random_at_t4_t8": fractions,
                "nn_beats_random_relative_decay_at_t4_t8": relative_counts,
                "random_reaching_sampled_threshold": sum(x is not None for x in brackets["random"]),
                "relative_error_t4": {"nn": float(relative[0, index]), "zero": float(relative[1, index]),
                    "mixed": float(relative[-1, index]), "random_median": float(np.median(relative[2:-1, index]))},
                "relative_error_t8": {"nn": float(relative[0, -1]), "zero": float(relative[1, -1]),
                    "mixed": float(relative[-1, -1]), "random_median": float(np.median(relative[2:-1, -1]))}})
    render_relative(relative_curves)
    output = {"status": "passed", "case_count": len(rows), "random_states": len(rows)*RANDOM_COUNT,
        "retraining": False, "new_dynamical_calculations": False, "cases": rows,
        "largest_time4_feature_disagreement": max(x["frozen_t4_max_feature_error"] for x in rows),
        "note": "Relative local RMS decay is a diagnostic, not a global-distance or slow-mode certificate",
        "source_sha256": sha(__file__)}
    (OUT/"audit.json").write_text(json.dumps(output, indent=2)+"\n")
    print(json.dumps(output, indent=2))


def render_relative(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.7), sharex=True, sharey=True)
    for case, relative, ax in zip(IDS, curves, axes.flat):
        lo, median, hi = np.quantile(relative[2:-1], [.05, .5, .95], axis=0)
        ax.fill_between(TIMES, lo, hi, color="#8E99A6", alpha=.28, label="Random: 5–95% range")
        ax.plot(TIMES, median, color="#626D79", lw=1.8, label="Random product: median")
        ax.plot(TIMES, relative[1], color="#D55E00", lw=2, label="All zero")
        ax.plot(TIMES, relative[-1], color="#009E73", lw=2, label="Maximally mixed")
        ax.plot(TIMES, relative[0], color="#0072B2", lw=2.6, label="NN product state")
        ax.axvline(4, color="#9A7B4F", ls="--", lw=.8)
        ax.set(yscale="log", xlim=(0, 8), ylim=(1e-3, 1.15), title=case.replace("test_n20_", "Case "))
        ax.grid(alpha=.14, which="both")
    for ax in axes[1]: ax.set_xlabel("Time (fixed per-site generator units)")
    for ax in axes[:, 0]: ax.set_ylabel("Local RMS error / its initial value")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .055), frameon=False, fontsize=9)
    fig.suptitle("Twenty qubits: relative decay of local-observable error", fontsize=15, y=.98)
    fig.text(.5, .93, "Each curve starts at 1: this separates relative decay from merely starting with smaller local error.", ha="center")
    fig.text(.5, .025, "Same approximate 3/4 patches and frozen states. This does not establish a faster global decay rate.", ha="center", fontsize=9)
    fig.subplots_adjust(top=.865, bottom=.2, hspace=.25, wspace=.15)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT/f"n20_relative_relaxation.{suffix}", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
