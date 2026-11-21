"""Frozen-NN advantage over the best simple baseline, n=2,...,8.

Run with BLAS threads set to one:
    python3 -m warmstart.mixed_nn.size_advantage --workers 2

Reuse completed n4/n6/n8 threshold experiments; evaluate n2/n3/n5/n7.
All use the same full-system trace-distance target and per-site clock.
The numerical evaluator and checkpoints are imported without modification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import time

import numpy as np

from . import global_threshold_curves as evaluator
from .model import load_model, predict_angles

ROOT = evaluator.ROOT
OUTPUT = ROOT / "results/mixed_nn_size_advantage_n2_n8_v1"
NEW_SIZES = (2, 3, 5, 7)
REUSE_SIZES = (4, 6, 8)
BOOTSTRAPS = 10000


def evaluate_size(n, model, workers):
    started = time.perf_counter()
    folder = OUTPUT / f"n{n}"
    seed = 2026111400 + n
    parameters = {"hx": .6, "hz_sites": [.2] * n, "beta": .75, "J": 1.}
    protocol = {
        "n": n, "parameters": parameters, "epsilon": evaluator.EPSILON,
        "random_count": 64, "random_seed": seed,
        "random_distribution": "Independent uniform Bloch sphere per site",
        "checkpoint_sha256": evaluator.EXPECTED,
        "driver_sha256": evaluator.sha(__file__),
        "evaluator_sha256": evaluator.sha(evaluator.__file__),
        "training_sizes": model.training_sizes,
        "state_order": ["nn", "zero", "mixed"] + [f"random_{i:03d}" for i in range(64)],
        "times": evaluator.TIMES.tolist(),
        "projection_trace_bound_tolerance": evaluator.TRACE_TOLERANCE,
        "rate_normalization": "per_site_xyz_over_sqrt3",
        "retraining": False, "patch_approximation": False,
        "audit": "Direct complex GKLS integration for NN, zero, mixed and first random",
    }
    if (folder / "protocol.json").exists():
        if json.loads((folder / "protocol.json").read_text()) != protocol:
            raise ArithmeticError(f"Resume protocol mismatch: n{n}")
        if (folder / "summary.json").exists():
            print(f"n{n}: reuse completed new-size evaluation", flush=True)
            return
    else:
        (folder / "states").mkdir(parents=True)
        evaluator.write(folder / "protocol.json", protocol)
    rng = np.random.default_rng(seed)
    theta = np.zeros((67, n)); phi = np.zeros_like(theta)
    theta[0] = predict_angles(model, np.asarray([[.6, *([.2] * n)]]),
                              allow_extrapolation=n < 6)[0]
    theta[3:] = np.arccos(rng.uniform(-1, 1, (64, n)))
    phi[3:] = rng.uniform(0, 2 * np.pi, (64, n))
    if not (folder / "preparations.npz").exists():
        np.savez_compressed(folder / "preparations.npz", theta=theta, phi=phi)
    else:
        with np.load(folder / "preparations.npz") as saved:
            np.testing.assert_array_equal(saved["theta"], theta)
            np.testing.assert_array_equal(saved["phi"], phi)
    problem = evaluator.build_problem(**parameters)
    context = {"problem": problem, "folder": folder, "previous": None,
               "theta": theta, "phi": phi, "workers": workers,
               "source_sha256": protocol["evaluator_sha256"]}
    pending = [i for i in range(67) if not (folder / "states" / f"{i:03d}.json").exists()]
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluator.evaluate_state, i, context): i for i in pending}
        complete = 67 - len(pending)
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as error:
                errors.append((futures[future], repr(error)))
                print(f"n{n}: failed state {futures[future]}: {error}", flush=True)
                continue
            complete += 1
            if record["index"] < 3 or complete % 16 == 0 or complete == 67:
                print(f"n{n}: {complete}/67; state {record['index']} "
                      f"time={record['hitting_time']:.6f}", flush=True)
    if errors:
        raise ArithmeticError(f"n{n}: failed state evaluations: {errors}")
    records = [json.loads((folder / "states" / f"{i:03d}.json").read_text()) for i in range(67)]
    curves = []
    for i in range(67):
        with np.load(folder / "states" / f"{i:03d}.npz") as data:
            curves.append(data["curve"].copy())
    hitting = np.asarray([r["hitting_time"] for r in records])
    # Explicit complex dtype also for I/d avoids an unnecessary complex-to-real
    # cast in the independent GKLS integration. These are the same preparations.
    initial = [np.eye(2**n, dtype=complex) / 2**n if i == 2 else
               evaluator.product_density(np.column_stack((theta[i], phi[i]))) for i in range(4)]
    audit_context = dict(context, previous={"initial_states": initial})
    check = evaluator.audit(audit_context, hitting)
    np.savez_compressed(folder / "curves.npz", times=evaluator.TIMES,
                        trace_distances=np.asarray(curves), hitting_times=hitting,
                        nn_angles=theta[0], random_theta=theta[3:], random_phi=phi[3:])
    evaluator.write(folder / "summary.json", {
        "status": "completed", "n": n, "epsilon": evaluator.EPSILON,
        "all_states_crossed_threshold": bool(np.all(np.asarray(curves)[:, -1] < evaluator.EPSILON)),
        "maximum_trace_error_bound": max(r["projection"]["trace_distance_error_bound_estimate"] for r in records),
        "maximum_basis_size": max(r["projection"]["basis_size"] for r in records),
        "direct_integration_audit": check, "physical_generator_checks": problem.diagnostics,
        "wall_seconds_current_invocation": time.perf_counter() - started,
        "weights_unchanged": evaluator.sha(evaluator.CHECKPOINT) == evaluator.EXPECTED,
    })


def collect(model):
    rows = []
    sources = []
    for n in range(2, 9):
        folder = ROOT / f"results/mixed_nn_n{n}_threshold_v1" if n in REUSE_SIZES else OUTPUT / f"n{n}"
        protocol = json.loads((folder / "protocol.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        assert summary["status"] == "completed" and summary["all_states_crossed_threshold"]
        assert protocol["parameters"] == {"hx": .6, "hz_sites": [.2] * n, "beta": .75, "J": 1.}
        assert protocol["epsilon"] == evaluator.EPSILON and protocol["random_count"] == 64
        assert protocol["checkpoint_sha256"] == evaluator.EXPECTED
        with np.load(folder / "curves.npz") as data:
            hitting = data["hitting_times"].copy()
            expected = predict_angles(model, np.asarray([[.6, *([.2] * n)]]),
                                      allow_extrapolation=n < 6)[0]
            np.testing.assert_allclose(data["nn_angles"], expected, rtol=0, atol=1e-12)
        assert hitting.shape == (67,) and np.all(np.isfinite(hitting)) and np.all(hitting > 0)
        nn, zero, mixed = map(float, hitting[:3])
        median = float(np.median(hitting[3:]))
        baselines = {"random_median": median, "maximally_mixed": mixed, "all_zero": zero}
        name = min(baselines, key=baselines.get)
        best = baselines[name]
        rng = np.random.default_rng(2026111420 + n)
        medians = np.median(rng.choice(hitting[3:], (BOOTSTRAPS, 64), replace=True), axis=1)
        bootstrap_best = np.minimum(medians, min(mixed, zero))
        rows.append({
            "n": n, "nn_time": nn, "random_median_time": median,
            "maximally_mixed_time": mixed, "all_zero_time": zero,
            "best_baseline": name, "best_baseline_time": best,
            "time_saved": best - nn, "speedup_ratio": best / nn,
            "time_saved_percent": 100 * (1 - nn / best),
            "time_saved_bootstrap_95": np.quantile(bootstrap_best - nn, [.025, .975]).tolist(),
            "speedup_ratio_bootstrap_95": np.quantile(bootstrap_best / nn, [.025, .975]).tolist(),
            "random_states_beaten": int(np.sum(nn < hitting[3:])),
            "size_seen_in_training": n in model.training_sizes,
        })
        sources.append({"n": n, "folder": str(folder.relative_to(ROOT)),
                        "curve_sha256": evaluator.sha(folder / "curves.npz"),
                        "protocol_sha256": evaluator.sha(folder / "protocol.json"),
                        "summary_sha256": evaluator.sha(folder / "summary.json")})
    return rows, sources


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2))
    n = np.asarray([r["n"] for r in rows])
    specs = [("time_saved", "time_saved_bootstrap_95", "Evolution time saved", 0., "#0072B2"),
             ("speedup_ratio", "speedup_ratio_bootstrap_95", "Speedup factor", 1., "#7653A5")]
    for ax, (key, interval, title, reference, color) in zip(axes, specs):
        values = np.asarray([r[key] for r in rows])
        bounds = np.asarray([r[interval] for r in rows])
        ax.axhline(reference, color="#555555", ls="--", lw=1)
        ax.plot(n, values, color=color, lw=2)
        for i, row in enumerate(rows):
            ax.vlines(n[i], bounds[i, 0], bounds[i, 1], color=color, lw=1.5)
            ax.hlines(bounds[i], n[i] - .05, n[i] + .05, color=color, lw=1.3)
            ax.plot(n[i], values[i], "o", ms=7, color=color,
                    markerfacecolor=color if row["size_seen_in_training"] else "white", zorder=4)
            ax.annotate(f"{values[i]:.2f}" + ("×" if key == "speedup_ratio" else ""),
                        (n[i], values[i]), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=10)
        low = min(reference, float(bounds.min()), float(values.min()))
        high = max(reference, float(bounds.max()), float(values.max()))
        span = max(.2, high - low)
        ax.set(xlim=(1.65, 8.35), xticks=n, ylim=(low - .09 * span, high + .22 * span),
               xlabel="Number of qubits n", title=title)
        ax.set_ylabel(r"$T_{\mathrm{best\ baseline}}-T_{\mathrm{NN}}$" if key == "time_saved" else
                      r"$T_{\mathrm{best\ baseline}}/T_{\mathrm{NN}}$")
        ax.grid(alpha=.15)
    fig.suptitle("Does the NN advantage grow with system size?", fontsize=16, y=.98)
    fig.text(.5, .905, r"$h_x=0.6,\ h_z=0.2,\ J=1,\ \beta=0.75$ · global trace-distance target $10^{-3}$",
             ha="center", fontsize=11)
    handles = [Line2D([], [], color="#555555", marker="o", linestyle="none", label="Trained sizes (6, 8)"),
               Line2D([], [], color="#555555", marker="o", markerfacecolor="white", linestyle="none", label="Untrained sizes")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .11), ncol=2, frameon=False, fontsize=10)
    fig.text(.5, .035, "Best baseline = min(random median, maximally mixed, all zero). Larger values mean greater NN advantage.\n"
             "One uniform-field chain per size; frozen NN. Error bars: bootstrap sampling range from 64 random states only.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.085, right=.98, bottom=.28, top=.79, wspace=.28)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"nn_advantage_n2_n8.{suffix}", dpi=190)
    plt.close(fig)


def run(workers):
    import torch
    torch.set_num_threads(1)
    assert evaluator.sha(evaluator.CHECKPOINT) == evaluator.EXPECTED
    model, _ = load_model(evaluator.CHECKPOINT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    snapshots = {"driver_source.py": Path(__file__), "evaluator_source.py": Path(evaluator.__file__)}
    for name, source in snapshots.items():
        target = OUTPUT / name
        if target.exists() and evaluator.sha(target) != evaluator.sha(source):
            raise ArithmeticError(f"Source changed during experiment: {source}")
        if not target.exists():
            shutil.copy2(source, target)
    old_hashes = {str(path): evaluator.sha(path) for n in REUSE_SIZES
                  for path in (ROOT / f"results/mixed_nn_n{n}_threshold_v1").iterdir() if path.is_file()}
    for n in NEW_SIZES:
        evaluate_size(n, model, workers)
    rows, sources = collect(model)
    assert evaluator.sha(evaluator.CHECKPOINT) == evaluator.EXPECTED
    assert all(evaluator.sha(path) == digest for path, digest in old_hashes.items())
    evaluator.write(OUTPUT / "summary.json", {
        "status": "completed", "epsilon": evaluator.EPSILON, "rows": rows, "sources": sources,
        "training_sizes": model.training_sizes, "checkpoint_sha256": evaluator.EXPECTED,
        "driver_sha256": evaluator.sha(__file__), "evaluator_sha256": evaluator.sha(evaluator.__file__),
        "best_baseline_definition": "min(median of 64 random-product hitting times, mixed hitting time, zero hitting time)",
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_scope": "Percentile resampling ranges for the random-median estimate, recomputing the minimum each time; not Hamiltonian-family or generalization uncertainty.",
        "limitations": "One fixed uniform-field open Ising chain per n; sizes 2-5 below training range, n7 unseen size. No asymptotic fit or universal scaling claim.",
        "weights_and_reused_results_unchanged": True,
    })
    plot(rows)
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    run(parser.parse_args().workers)
