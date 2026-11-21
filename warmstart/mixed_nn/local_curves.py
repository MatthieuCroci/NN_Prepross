"""Frozen n=20 local-relaxation experiment; no training or global simulation.

Run: python3 -m warmstart.mixed_nn.local_curves
Replot saved results: python3 -m warmstart.mixed_nn.local_curves --plot-only

Reuse one KMS Lanczos basis per observable for all requested times and states.
Unlike training's real-only cache, this evaluates full complex product states.
Spatial truncation error is not bounded by the numerical Krylov checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import expm, eigh

from .model import load_model, predict_angles
from ..krylov_patch.backend import (
    build_problem, lanczos_evolve, _layout, _pauli_energy, DEFAULT_KRYLOV_OPTIONS,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/n20_local_curves_v1"
CHECKPOINT = ROOT / "runs/mixed_nn_v1/selected.pt"
EXPECTED_CHECKPOINT = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"
TIMES = np.linspace(0., 8., 33)
IDS = [f"test_n20_h{i:03d}" for i in range(4)]
RANDOM_COUNT = 64
THRESHOLD = .01  # Local RMS error, not global trace distance.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def projection_curve(problem, observable, times):
    """Return a checked reusable Lanczos basis and physical-time coefficients.

    Uses the frozen backend's two-pass reorthogonalization and residual bound.
    The Metzler residual integral is nondecreasing in time, so the longest-time
    bound controls every earlier time. Individual grid bounds are also checked.
    """
    options = DEFAULT_KRYLOV_OPTIONS
    d = 2 ** problem.n
    weighted = problem.scale * observable
    if not np.any(weighted.imag):
        vector, phase = weighted.real.reshape(-1), 1.
    elif not np.any(weighted.real):
        vector, phase = weighted.imag.reshape(-1), 1j
    else:
        raise ValueError("Expected real or imaginary Pauli sector")
    norm = float(np.linalg.norm(vector))
    tolerance = options["atol"] + options["rtol"] * np.linalg.norm(observable)
    cap = min(options["max_basis"], d*d)
    basis = np.empty((d*d, cap))
    basis[:, 0] = vector / norm
    alphas, betas = [], []
    defect_squared, previous = 0., None
    inverse_scale = 1 / problem.scale.min()
    for index in range(cap):
        q = basis[:, index]
        action = problem.parent_action(q.reshape(d, d)).reshape(-1)
        work = action.copy()
        if index:
            work -= betas[-1] * basis[:, index-1]
        alpha = float(q @ work)
        work -= alpha*q
        active = basis[:, :index+1]
        correction = np.zeros_like(work)
        for _ in range(2):
            removed = active @ (active.T @ work)
            work -= removed
            correction += removed
        defect_squared += float(correction @ correction)
        beta = float(np.linalg.norm(work))
        alphas.append(alpha)
        size = index+1
        breakdown = beta <= 64*np.finfo(float).eps*max(1., np.linalg.norm(action))
        check = breakdown or size == cap or (size >= options["min_basis"] and size % options["check_every"] == 0)
        if check:
            projected = np.diag(alphas)
            if size > 1:
                projected += np.diag(betas, 1)+np.diag(betas, -1)
            eigenvalues, eigenvectors = eigh(projected)
            minimum = float(eigenvalues[0])
            if minimum < -1e-9*max(1., np.abs(eigenvalues).max()):
                raise ArithmeticError("Nonpositive KMS parent projection")
            signs = (-1.)**np.arange(size)
            augmented = np.zeros((size+1, size+1))
            augmented[:size, :size] = -(signs[:, None]*projected*signs[None, :])
            augmented[0, size] = 1.

            def error_bound(t):
                small = expm(t*augmented)
                integral = float(small[size-1, size])
                if integral < -1e-14:
                    raise ArithmeticError("Negative residual integral")
                return float(norm*inverse_scale*(beta*max(0., integral)
                    + np.sqrt(defect_squared)*t*np.exp(t*max(0., -minimum))))

            bound = error_bound(times[-1])
            column = eigenvectors @ (np.exp(-times[-1]*eigenvalues)*eigenvectors[0])
            difference = np.inf if previous is None else float(norm*inverse_scale*np.linalg.norm(
                column - np.pad(previous, (0, size-len(previous)))))
            if bound <= tolerance and (breakdown or difference <= tolerance):
                bounds = [error_bound(float(t)) for t in times]
                if max(bounds) > tolerance:
                    raise ArithmeticError("Earlier-time Krylov bound failed")
                coefficients = norm*(eigenvectors @ (
                    np.exp(-eigenvalues[:, None]*times[None, :])*eigenvectors[0, :, None]))
                return active.copy(), coefficients, phase, {
                    "iterations": size, "max_error_bound_estimate": max(bounds),
                    "physical_tolerance": float(tolerance), "bounds": bounds,
                    "converged": True, "recurrence_defect": float(np.sqrt(defect_squared)),
                }
            previous = column
        if breakdown:
            break
        if size < cap:
            betas.append(beta)
            basis[:, size] = work/beta
    raise ArithmeticError(f"Curve projection did not converge within {size} vectors")


def product_kets(theta, phi, start, end):
    ket = np.ones((len(theta), 1), dtype=complex)
    for site in range(start, end+1):
        local = np.stack((np.cos(theta[:, site]/2),
                          np.exp(1j*phi[:, site])*np.sin(theta[:, site]/2)), axis=1)
        ket = (ket[:, :, None]*local[:, None, :]).reshape(len(theta), -1)
    return ket


def initial_moments(theta, phi, specs):
    bloch = {"x": np.sin(theta)*np.cos(phi), "y": np.sin(theta)*np.sin(phi), "z": np.cos(theta)}
    return np.asarray([np.prod([bloch[axis][:, site] for site, axis in spec], axis=0)
                       for spec in specs]).T


def threshold_bracket(curve, times=TIMES):
    # Last sampled violation, so a transient dip is not called sustained settling.
    bad = np.flatnonzero(curve > THRESHOLD)
    if not len(bad):
        return [0., 0.]
    last = int(bad[-1])
    return None if last == len(times)-1 else [float(times[last]), float(times[last+1])]


def evaluate_case(row, model, case_index):
    started = time.perf_counter()
    folder = ROOT / "datasets/mixed_nn_v1/cache" / row["id"]
    manifest = json.loads((folder/"case_manifest.json").read_text())
    for filename in ("values.npz", "record.json"):
        if sha(folder/filename) != manifest["artifacts_sha256"][filename]:
            raise ArithmeticError("Frozen input hash mismatch")
    with np.load(folder/"values.npz") as stored:
        target = stored["target"].copy()
    rng = np.random.default_rng(2026111401+case_index)
    theta = np.zeros((RANDOM_COUNT+2, 20))
    phi = np.zeros_like(theta)
    theta[0] = predict_angles(model, np.asarray([row["features"]]))[0]
    theta[2:] = np.arccos(rng.uniform(-1., 1., (RANDOM_COUNT, 20)))
    phi[2:] = rng.uniform(0., 2*np.pi, (RANDOM_COUNT, 20))
    specs, intervals, grouped = _layout(20, 3, None, 8)
    moments = np.empty((RANDOM_COUNT+3, len(TIMES), len(specs)))
    own_targets = np.empty(len(specs))
    diagnostics, crosschecks = [], []
    audit_interval = (6, 13)  # Interior eight-site patch of this n20 chain.
    # Includes even and odd Y parity, testing complex phases as well as real states.
    audit_specs = {((9, "x"), (10, "x")), ((9, "x"), (10, "y")), ((9, "z"), (10, "z"))}
    for interval_index, (start, end) in enumerate(sorted(grouped)):
        p = row["parameters"]
        problem = build_problem(p["hx"], p["hz_sites"][start:end+1], p["beta"], p["J"])
        d = 2**problem.n
        kets = product_kets(theta, phi, start, end) @ problem.energy_vectors
        # For Tr(rho O), flattened O_ij contracts against rho_ji.
        transposed_density = kets.conj()[:, :, None]*kets[:, None, :]
        weighted = transposed_density / problem.scale
        real_weights = np.concatenate((weighted.real.reshape(len(theta), -1),
            (np.eye(d)/(d*problem.scale)).reshape(1, -1)), axis=0)
        imaginary_weights = np.concatenate((-weighted.imag.reshape(len(theta), -1),
                                             np.zeros((1, d*d))), axis=0)
        for index in grouped[start, end]:
            local_spec = tuple((site-start, axis) for site, axis in specs[index])
            observable = _pauli_energy(local_spec, problem.n, problem.energy_vectors)
            own_targets[index] = float(np.real(np.diag(observable) @ problem.gibbs_eigenvalues))
            basis, coefficients, phase, diagnostic = projection_curve(problem, observable, TIMES)
            weights = real_weights if phase == 1 else imaginary_weights
            moments[:, :, index] = (weights @ basis) @ coefficients
            diagnostics.append({"observable": index, "interval": [start, end], **diagnostic})
            if (start, end) == audit_interval and specs[index] in audit_specs:
                for t in (4., 8.):
                    evolved, check = lanczos_evolve(problem, observable, t)
                    reference = np.einsum("bi,ij,bj->b", kets.conj(), evolved, kets, optimize=True)
                    reference = np.r_[reference, np.trace(evolved)/d]
                    error = float(np.max(np.abs(reference-moments[:, np.flatnonzero(TIMES == t)[0], index])))
                    if error > 1e-8:
                        raise ArithmeticError("Independent single-time complex observable check failed")
                    crosschecks.append({"observable": index, "time": t, "max_error": error,
                                        "single_time_converged": check["converged"]})
        print(f"{row['id']}: patch {interval_index+1}/{len(grouped)} complete", flush=True)
    initial = np.concatenate((initial_moments(theta, phi, specs), np.zeros((1, len(specs)))))
    initial_error = float(np.max(np.abs(moments[:, 0]-initial)))
    if initial_error > 1e-8 or np.max(np.abs(moments)) > 1+1e-8 or len(crosschecks) != 6:
        raise ArithmeticError("Initial Bloch moments, physical range or audit coverage failed")
    errors = moments-target[None, None, :]
    rms = np.sqrt(np.mean(errors**2, axis=-1))
    maximum = np.max(np.abs(errors), axis=-1)
    floor = float(np.sqrt(np.mean((own_targets-target)**2)))
    t4 = int(np.flatnonzero(TIMES == 4)[0])
    previous = json.loads((ROOT/f"results/mixed_nn_v1/records/{row['id']}.json").read_text())
    reproduction = {name: abs(float(rms[i, t4]**2)-previous["rewards"][name])
                    for name, i in (("nn", 0), ("zero", 1))}
    if max(reproduction.values()) > 1e-10:
        raise ArithmeticError("Frozen time-four result did not reproduce")
    report = {"id": row["id"], "parameters": row["parameters"], "random_seed": 2026111401+case_index,
        "rms_at_time4": {"nn": float(rms[0, t4]), "zero": float(rms[1, t4]),
            "mixed": float(rms[-1, t4]), "random_median": float(np.median(rms[2:-1, t4])),
            "random_minimum": float(rms[2:-1, t4].min()),
            "nn_beats_random_count": int(np.sum(rms[0, t4] < rms[2:-1, t4]))},
        "rms_at_time8": {"nn": float(rms[0, -1]), "zero": float(rms[1, -1]),
            "mixed": float(rms[-1, -1]), "random_median": float(np.median(rms[2:-1, -1]))},
        "sampled_sustained_threshold_brackets": {"nn": threshold_bracket(rms[0]),
            "zero": threshold_bracket(rms[1]), "mixed": threshold_bracket(rms[-1]),
            "random": [threshold_bracket(x) for x in rms[2:-1]]},
        "patch_equilibrium_mismatch_rms": floor,
        "checks": {"initial_moments_error": initial_error, "time4_reproduction": reproduction,
            "single_time_complex_replays": crosschecks,
            "maximum_krylov_bound": max(x["max_error_bound_estimate"] for x in diagnostics),
            "maximum_basis_size": max(x["iterations"] for x in diagnostics),
            "all_krylov_converged": all(x["converged"] for x in diagnostics)},
        "wall_seconds": time.perf_counter()-started}
    np.savez_compressed(OUT/f"{row['id']}.npz", times=TIMES, theta=theta, phi=phi,
        moments=moments, rms=rms, maximum_error=maximum, thermal_target=target,
        patch_equilibrium=own_targets)
    write_json(OUT/f"{row['id']}.json", report)
    write_json(OUT/f"{row['id']}_krylov.json", diagnostics)
    print(f"{row['id']}: {report['rms_at_time4']}; {report['wall_seconds']:.1f}s", flush=True)
    return report


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.), sharex=True, sharey=True)
    for case, ax in zip(IDS, axes.flat):
        with np.load(OUT/f"{case}.npz") as stored:
            rms, times = stored["rms"], stored["times"]
        report = json.loads((OUT/f"{case}.json").read_text())
        lo, med, hi = np.quantile(rms[2:-1], [.05, .5, .95], axis=0)
        ax.fill_between(times, lo, hi, color="#8E99A6", alpha=.28, label="Random: 5–95% range")
        ax.plot(times, med, color="#626D79", lw=1.8, label="Random product: median")
        ax.plot(times, rms[1], color="#D55E00", lw=2, label="All zero")
        ax.plot(times, rms[-1], color="#009E73", lw=2, label="Maximally mixed")
        ax.plot(times, rms[0], color="#0072B2", lw=2.6, label="NN product state")
        ax.axhline(THRESHOLD, color="black", ls=":", lw=1, label="Local RMS threshold 0.01")
        ax.axvline(4., color="#9A7B4F", ls="--", lw=.8)
        ax.set(yscale="log", xlim=(0, 8), ylim=(1e-4, 1),
            title=f"{case.replace('test_n20_', 'Case ')} · $h_x$={report['parameters']['hx']:.3f}")
        ax.grid(alpha=.14, which="both")
        ax.text(.98, .95, f"Patch equilibrium mismatch: {report['patch_equilibrium_mismatch_rms']:.1e}",
                ha="right", va="top", transform=ax.transAxes, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Time (fixed per-site generator units)")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMS error of 231 local Pauli expectations")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, .075), frameon=False, fontsize=9)
    fig.suptitle("Twenty qubits: local-observable relaxation with a frozen NN", fontsize=15, y=.98)
    fig.text(.5, .935, r"$\beta=0.75$, $J=1$ · dynamics buffer 3 / thermal buffer 4 · 64 random product states per case", ha="center", fontsize=10)
    fig.text(.5, .035, "Approximate patch dynamics, not global trace-distance convergence. Dashed vertical line: training time t=4.\n"
             "Shading is variation among random states, not uncertainty in the patch approximation.", ha="center", fontsize=9)
    fig.subplots_adjust(top=.87, bottom=.22, hspace=.26, wspace=.15)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT/f"n20_local_relaxation.{suffix}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        render()
        return
    if OUT.exists():
        raise FileExistsError(f"Protecting existing experiment: {OUT}")
    started = time.perf_counter()
    import torch
    torch.set_num_threads(1)
    if sha(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ArithmeticError("Selected checkpoint changed")
    training = json.loads((ROOT/"runs/mixed_nn_v1/manifest.json").read_text())
    frozen = training["provenance"]["source_fingerprints"]
    for filename, expected in frozen.items():
        if sha(ROOT/filename) != expected:
            raise ArithmeticError(f"Frozen source changed: {filename}")
    model, _ = load_model(CHECKPOINT)
    design = json.loads((ROOT/"datasets/mixed_nn_v1/design.json").read_text())
    rows = [next(row for row in design if row["id"] == case) for case in IDS]
    OUT.mkdir()
    protocol = {"n": 20, "beta": .75, "J": 1., "case_ids": IDS,
        "selection": "First four reserved n20 cases, no selection on the new curves",
        "times": TIMES.tolist(), "random_count_per_case": RANDOM_COUNT,
        "random_distribution": "Independent uniform Bloch sphere on each site; cos(theta) uniform [-1,1], phi uniform [0,2pi)",
        "state_order": ["nn", "zero"]+[f"random_{i:03d}" for i in range(RANDOM_COUNT)]+["mixed"],
        "random_seed_base": 2026111401, "dynamics_buffer": 3, "thermal_buffer": 4,
        "threshold": THRESHOLD, "threshold_metric": "local RMS, not trace distance",
        "threshold_reporting": "Grid bracket after last violation, below threshold at all later sampled points through t=8; no guarantee between samples or after t=8",
        "checkpoint_sha256": EXPECTED_CHECKPOINT, "source_sha256": sha(__file__),
        "immutable_source_hashes": frozen, "retraining": False,
        "scope": "Approximate local moments only. No full n20 density matrix or dynamics at another chain length."}
    write_json(OUT/"protocol.json", protocol)
    reports = [evaluate_case(row, model, i) for i, row in enumerate(rows)]
    unchanged = sha(CHECKPOINT) == EXPECTED_CHECKPOINT and all(sha(ROOT/p) == h for p, h in frozen.items())
    if not unchanged:
        raise ArithmeticError("Frozen artifacts changed during evaluation")
    summary = {"status": "completed", "cases": reports, "unchanged_frozen_artifacts": unchanged,
        "wall_seconds": time.perf_counter()-started, "global_convergence_certified": False,
        "case_artifacts": {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}}
    write_json(OUT/"summary.json", summary)
    render()
    print(f"Completed in {summary['wall_seconds']:.1f}s; {OUT}", flush=True)


if __name__ == "__main__":
    main()
