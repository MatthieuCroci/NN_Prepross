"""Bounded n=4 local-longitudinal-field feasibility diagnostic, not a dataset.

Run from the project: python3 experiments/local_fields_feasibility.py
This leaves every frozen core/config/data/run file unchanged. SpectralProblem.hz
stores an array ONLY in this diagnostic; no uniform-field-only methods are used.
Best achieved controls are retained even when a local optimizer hits its budget.
"""

from __future__ import annotations

import os
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import minimize, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warmstart.physics import PAULI, SpectralProblem, build_problem, product_density, site_operator
from warmstart.teacher import _Evaluator


CASES = [
    {"id": f"{name}_beta_{beta:g}", "hx": hx, "hz_sites": fields, "beta": beta}
    for name, hx, fields in [
        ("gradient", .4, [.1, .15, .25, .3]),
        ("alternating", .8, [.1, .3, .1, .3])]
    for beta in [.75, 1.5]
]


class BudgetReached(RuntimeError):
    pass


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def build_local_problem(hx, hz_sites, beta):
    """Same Gaussian-KMS equations as the frozen builder, with local hz_i."""
    n, d = 4, 16
    hz = np.asarray(hz_sites, dtype=float)
    if hz.shape != (4,) or not np.isfinite(hz).all() or not np.isfinite([hx, beta]).all() or beta <= 0:
        raise ValueError("Require finite scalar hx, four longitudinal fields, and positive beta")
    local = {(axis, i): site_operator(axis, i, n) for axis in PAULI for i in range(n)}
    hamiltonian = np.zeros((d, d), dtype=complex)
    for i in range(n):
        hamiltonian -= hx * local["x", i] + hz[i] * local["z", i]
        if i + 1 < n:
            hamiltonian -= local["z", i] @ local["z", i + 1]
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-beta * (energies - energies[0]))
    probabilities /= probabilities.sum()
    if probabilities.min() < 1e-14:
        raise ArithmeticError("Gibbs state is too ill-conditioned")
    frequency = beta * (energies[:, None] - energies[None, :])
    filtered = np.exp(-(frequency + 1) ** 2 / 8 + 1 / 8)
    proposals = [local[axis, i] / np.sqrt(3 * n) for i in range(n) for axis in PAULI]
    jumps = np.array([filtered * (vectors.conj().T @ proposal @ vectors) for proposal in proposals])
    r = sum((jump.conj().T @ jump for jump in jumps)) / 2
    coherent = 1j * np.tanh(frequency / 4) * r
    identity = np.eye(d)
    generator = -1j * (np.kron(coherent, identity) - np.kron(identity, coherent.T))
    for jump in jumps:
        square = jump.conj().T @ jump
        generator += np.kron(jump, jump.conj())
        generator -= (np.kron(square, identity) + np.kron(identity, square.T)) / 2
    scale = np.outer(probabilities ** .25, probabilities ** .25).reshape(-1)
    raw_parent = -generator * scale[None, :] / scale[:, None]
    parent_norm = max(1., float(np.linalg.norm(raw_parent)))
    hermitian_error = float(np.linalg.norm(raw_parent - raw_parent.conj().T) / parent_norm)
    stationarity_error = float(np.linalg.norm(generator @ np.diag(probabilities).reshape(-1)))
    trace_error = float(np.linalg.norm(identity.reshape(-1) @ generator))
    if max(hermitian_error, stationarity_error, trace_error) > 1e-9:
        raise ArithmeticError("KMS, stationarity, or trace preservation failed")
    parent = (raw_parent + raw_parent.conj().T) / 2
    rates, modes = np.linalg.eigh(parent)
    tolerance = 1e-10 * max(1., float(np.max(np.abs(rates))))
    zero_count = int(np.count_nonzero(np.abs(rates) <= tolerance))
    if abs(rates[0]) > tolerance or rates[1] <= tolerance or zero_count != 1:
        raise ArithmeticError("A unique resolved zero mode was not found")
    zero_vector = np.diag(np.sqrt(probabilities)).reshape(-1)
    zero_residual = float(np.linalg.norm(parent @ zero_vector))
    alignment_error = float(np.linalg.norm(zero_vector - modes[:, 0] * np.vdot(modes[:, 0], zero_vector)))
    relative_error = float(max(np.linalg.norm(raw_parent - raw_parent.conj().T) / 2,
                               zero_residual, abs(rates[0])) / rates[1])
    if relative_error > 1e-6 or alignment_error > 1e-6:
        raise ArithmeticError("Construction error is too large relative to the gap")
    rates[0] = 0.
    diagnostics = {"stationarity_error": stationarity_error, "trace_preservation_error": trace_error,
                   "parent_hermiticity_relative_error": hermitian_error,
                   "parent_zero_mode_error": zero_residual, "kernel_alignment_error": alignment_error,
                   "construction_error_relative_to_gap": relative_error,
                   "gibbs_min_eigenvalue": float(probabilities.min()), "gap": float(rates[1]),
                   "zero_modes_at_tolerance": zero_count, "spectral_tolerance": tolerance,
                   "hz_array_is_diagnostic_only": True}
    return SpectralProblem(n, float(hx), hz.copy(), float(beta), hamiltonian, vectors,
                           probabilities, jumps, coherent, generator, parent, rates, modes, diagnostics)


def density(theta):
    return product_density(np.column_stack([theta, np.zeros(4)]))


class Objective:
    def __init__(self, problem, deadline):
        self.evaluator = _Evaluator(problem, .01, 1e-9, 1e-10)
        self.deadline = deadline
        self.cache = {}

    def evaluate(self, theta):
        if time.perf_counter() >= self.deadline:
            raise BudgetReached("Per-case or total compute deadline reached")
        theta = (np.asarray(theta, float) + np.pi) % (2 * np.pi) - np.pi
        if theta.shape != (4,):
            raise ValueError("Require four site Ry angles")
        key = tuple(float(x) for x in theta)
        if key not in self.cache:
            self.cache[key] = float(self.evaluator.hitting_time(density(theta)))
        return self.cache[key], key


def search_family(objective, family, seeds, inherited=(), maxfev=1000):
    """Bounded multistart search; keep every evaluated and inherited candidate."""
    start = time.perf_counter()
    before = objective.evaluator.state_evaluations
    candidates = set(inherited)
    attempts = []
    def embed(x):
        x = np.atleast_1d(x)
        return np.repeat(x[0], 4) if family == "shared" else x[[0, 1, 1, 0]] if family == "tied" else x
    def value(x):
        elapsed, key = objective.evaluate(embed(x))
        candidates.add(key)
        return elapsed
    budget_reached = False
    try:
        if family == "shared":
            grid = np.linspace(-np.pi, np.pi, 64, endpoint=False)
            grid_values = np.array([value([x]) for x in grid])
            step = 2 * np.pi / len(grid)
            for index in np.argsort(grid_values)[:2]:
                result = minimize_scalar(lambda x: value([x]),
                                         bounds=(grid[index] - step, grid[index] + step),
                                         method="bounded", options={"xatol": 1e-7, "maxiter": 100})
                attempts.append({"method": "bounded_scalar", "success": bool(result.success),
                                 "message": str(result.message), "nfev": int(result.nfev),
                                 "theta": [float(result.x)], "returned_time": float(result.fun)})
        else:
            for seed in seeds:
                value(seed)
                seed = np.asarray(seed, float)
                simplex = np.tile(seed, (len(seed) + 1, 1))
                simplex[1:] += .12 * np.eye(len(seed))
                result = minimize(value, seed, method="Nelder-Mead", options={
                    "maxfev": maxfev, "maxiter": maxfev, "xatol": 1e-6, "fatol": 1e-8,
                    "initial_simplex": simplex})
                attempts.append({"method": "Nelder-Mead", "seed": seed.tolist(),
                                 "success": bool(result.success), "message": str(result.message),
                                 "nfev": int(result.nfev), "nit": int(result.nit),
                                 "theta": result.x.tolist(), "returned_time": float(result.fun)})
            best = min(candidates, key=lambda key: objective.cache[key])
            initial = np.array([best[0], best[1]]) if family == "tied" else np.array(best)
            result = minimize(value, initial, method="Powell", options={
                "maxfev": maxfev, "maxiter": 100, "xtol": 1e-6, "ftol": 1e-8,
                "direc": .12 * np.eye(len(initial))})
            attempts.append({"method": "Powell", "seed": initial.tolist(),
                             "success": bool(result.success), "message": str(result.message),
                             "nfev": int(result.nfev), "nit": int(result.nit),
                             "theta": result.x.tolist(), "returned_time": float(result.fun)})
    except BudgetReached:
        budget_reached = True
    if not candidates:
        raise BudgetReached("No candidate was evaluated within the compute budget")
    best = min(candidates, key=lambda key: (objective.cache[key], key))
    best_time = objective.cache[best]
    return {"family": family, "theta_sites": list(best), "t_epsilon": best_time,
            "global_optimum_certified": False, "budget_reached": budget_reached,
            "any_optimizer_success": any(a["success"] for a in attempts),
            "returned_converged_candidate_within_1e_minus_6_relative": any(
                a["success"] and a["returned_time"] <= best_time + 1e-6 * max(1., best_time) for a in attempts),
            "new_hitting_time_evaluations": objective.evaluator.state_evaluations - before,
            "candidate_count_including_inherited": len(candidates), "inherited_candidate_count": len(set(inherited)),
            "wall_seconds": time.perf_counter() - start, "attempts": attempts}, candidates


def direct_check(problem, evaluator, theta, elapsed):
    rho = density(theta)
    energy_rho = problem.energy_vectors.conj().T @ rho @ problem.energy_vectors
    coefficients = problem.coefficients(rho)
    sigma = np.diag(problem.gibbs_eigenvalues)
    offset = max(1e-6, .001 * max(1., elapsed))
    rows = []
    for label, t in [("before", max(0., elapsed - offset)), ("at", elapsed), ("after", elapsed + offset)]:
        direct = (expm(t * problem.liouvillian) @ energy_rho.reshape(-1)).reshape(16, 16)
        hermitian = (direct + direct.conj().T) / 2
        distance = float(np.abs(np.linalg.eigvalsh(hermitian - sigma)).sum() / 2)
        spectral = sigma + evaluator.energy_delta(coefficients, t)
        rows.append({"position": label, "time": t, "trace_distance": distance,
                     "direct_spectral_norm": float(np.linalg.norm(direct - spectral)),
                     "trace_error": float(abs(np.trace(direct) - 1)),
                     "hermiticity_error": float(np.linalg.norm(direct - direct.conj().T)),
                     "minimum_eigenvalue": float(np.linalg.eigvalsh(hermitian).min())})
    tolerance = 1e-7
    valid = (abs(rows[1]["trace_distance"] - .01) <= tolerance
             and rows[0]["trace_distance"] >= .01 - tolerance
             and rows[2]["trace_distance"] <= .01 + tolerance
             and all(r["direct_spectral_norm"] <= tolerance and r["trace_error"] <= tolerance
                     and r["hermiticity_error"] <= tolerance and r["minimum_eigenvalue"] >= -tolerance for r in rows))
    return {"valid": bool(valid), "tolerance": tolerance, "method": "expm_of_original_generator",
            "samples": rows, "threshold_residual": abs(rows[1]["trace_distance"] - .01)}


def run(output, seconds=120.):
    if not 0 < seconds <= 120:
        raise ValueError("This diagnostic is capped at 120 seconds of computation")
    output = output.resolve()
    if not output.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Output must remain under project results/")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Refusing to overwrite existing diagnostic results")
    output.mkdir(parents=True, exist_ok=True)
    source_names = ["experiments/local_fields_feasibility.py", "warmstart/physics.py", "warmstart/teacher.py"]
    fingerprints = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names}
    started = time.perf_counter()
    deadline = started + seconds
    original = build_problem(n=4, hx=.6, hz=.2, beta=1.)
    local = build_local_problem(.6, [.2] * 4, 1.)
    uniform = {"hamiltonian_frobenius_difference": float(np.linalg.norm(original.hamiltonian - local.hamiltonian)),
               "energy_basis_liouvillian_frobenius_difference": float(np.linalg.norm(original.liouvillian - local.liouvillian)),
               "gibbs_frobenius_difference": float(np.linalg.norm(original.gibbs - local.gibbs)),
               "diagnostics": local.diagnostics}
    uniform["valid"] = max(uniform[key] for key in uniform if key.endswith("difference")) < 1e-12
    write_json(output / "uniform_limit.json", uniform)
    if not uniform["valid"]:
        raise ArithmeticError("Uniform-limit comparison failed")
    print("Uniform-limit Hamiltonian, generator and Gibbs state agree.", flush=True)
    results = []
    for case in CASES:
        if time.perf_counter() >= deadline - 3:
            break
        case_started = time.perf_counter()
        problem = build_local_problem(case["hx"], case["hz_sites"], case["beta"])
        build_seconds = time.perf_counter() - case_started
        objective = Objective(problem, min(deadline - 2, case_started + 25))
        field = np.arctan2(case["hx"], case["hz_sites"])
        benchmark_seconds = []
        for _ in range(5):
            t0 = time.perf_counter()
            benchmark_time = objective.evaluator.hitting_time(density(field))
            benchmark_seconds.append(time.perf_counter() - t0)
        shared, shared_candidates = search_family(objective, "shared", [])
        theta_shared = shared["theta_sites"][0]
        tied_seeds = [[theta_shared] * 2, [float(np.mean(field[[0, 3]])), float(np.mean(field[[1, 2]]))],
                      [np.pi / 2] * 2, [0.] * 2]
        tied, tied_candidates = search_family(objective, "tied", tied_seeds, shared_candidates, maxfev=1000)
        degree = np.array([1., 2., 2., 1.])
        four_seeds = [tied["theta_sites"], field, np.arctan2(case["hx"], np.array(case["hz_sites"]) + degree),
                      np.random.default_rng(2026111307).uniform(-np.pi, np.pi, 4)]
        four, _ = search_family(objective, "four", four_seeds, tied_candidates, maxfev=1500)
        verification = direct_check(problem, objective.evaluator, four["theta_sites"], four["t_epsilon"])
        nested = four["t_epsilon"] <= tied["t_epsilon"] <= shared["t_epsilon"]
        record = {**case, "n": 4, "epsilon": .01, "physics_diagnostics": problem.diagnostics,
                  "build_wall_seconds": build_seconds,
                  "hitting_time_timing": {"repeats": 5, "median_seconds": float(np.median(benchmark_seconds)),
                                          "all_seconds": benchmark_seconds, "field_aligned_time": benchmark_time},
                  "searches": {"shared": shared, "tied": tied, "four": four},
                  "nested_achieved_times": bool(nested), "four_angle_direct_verification": verification,
                  "evaluation_counts": {"total_state_hitting_times_including_five_timing_calls": objective.evaluator.state_evaluations,
                                        "spectral_distance_evaluations": objective.evaluator.distance_evaluations,
                                        "distinct_optimization_states": len(objective.cache)},
                  "retained_main_matrix_bytes": int(sum(x.nbytes for x in [problem.liouvillian, problem.parent,
                                                        problem.modes, objective.evaluator.scaled_modes])),
                  "wall_seconds": time.perf_counter() - case_started,
                  "status": "valid_bounded_diagnostic" if nested and verification["valid"] else "failed_verification",
                  "not_a_certified_teacher_label": True}
        write_json(output / (case["id"] + ".json"), record)
        results.append(record)
        print(f"{case['id']}: shared={shared['t_epsilon']:.6g}, tied={tied['t_epsilon']:.6g}, "
              f"four={four['t_epsilon']:.6g}; evaluations={len(objective.cache)}; "
              f"wall={record['wall_seconds']:.2f}s; direct_valid={verification['valid']}", flush=True)
    unchanged = fingerprints == {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_names}
    summary = {"purpose": "bounded feasibility timing only; not a dataset or reliable control-gain estimate",
               "status": "completed" if len(results) == 4 and all(r["status"] == "valid_bounded_diagnostic" for r in results) else "partial_or_failed",
               "source_fingerprints": fingerprints, "sources_unchanged": unchanged,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                               "blas_threads": 1},
               "specification": {"n": 4, "J": 1, "hx": "global scalar", "hz": "four site fields",
                                 "sampler": "gaussian_kms_v1", "proposal_normalization": "local_xyz_over_sqrt_3n",
                                 "epsilon": .01, "control": "four independent site Ry angles",
                                 "max_compute_seconds": seconds, "max_search_seconds_per_case": 25,
                                 "search": "64-point shared scan plus2bounded; tied4NM1000+Powell1000; four4NM1500+Powell1500",
                                 "random_seed": 2026111307, "cases": CASES},
               "uniform_limit": uniform, "completed_cases": len(results),
               "wall_seconds": time.perf_counter() - started,
               "case_summaries": [{"id": r["id"], "wall_seconds": r["wall_seconds"],
                                   "build_wall_seconds": r["build_wall_seconds"],
                                   "median_hitting_time_seconds": r["hitting_time_timing"]["median_seconds"],
                                   "times": {name: item["t_epsilon"] for name, item in r["searches"].items()},
                                   "new_objective_evaluations": {name: item["new_hitting_time_evaluations"] for name, item in r["searches"].items()},
                                   "any_budget_reached": any(item["budget_reached"] for item in r["searches"].values()),
                                   "direct_valid": r["four_angle_direct_verification"]["valid"]} for r in results]}
    write_json(output / "summary.json", summary)
    print(f"Diagnostic {summary['status']}: {len(results)} cases in {summary['wall_seconds']:.2f}s; {output}", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/local_fields_feasibility_v1")
    parser.add_argument("--seconds", type=float, default=120.)
    args = parser.parse_args()
    run(args.output, args.seconds)
