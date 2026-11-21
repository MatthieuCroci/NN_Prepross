"""Reproducible first product-state optimization experiment; no NN training.

Cases and budgets are fixed before running. Local optimizers provide achievable
states, not certified global optima. All comparisons use the same generator.
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import brentq, minimize
import torch

from torch_objective import SpectralObjective
from warm_start import PAULI, build_problem, product_density, trace_distance


CASES = [(.3, 0., 1.), (.3, 0., 3.), (.3, .2, 1.),
         (.3, .2, 3.), (.9, .2, 1.), (.9, .2, 3.)]
EPSILON = .01
SEED = 20261112


class Evaluator:
    """Cache state coefficients during root searches; evaluate in energy basis."""

    def __init__(self, problem):
        self.problem = problem
        self.scaled_modes = problem.scale.reshape(-1, 1) * problem.modes

    def distance(self, coefficients, time):
        delta = (self.scaled_modes @ (np.exp(-time * self.problem.decay_rates)
                                     * coefficients)).reshape(2**self.problem.n, -1)
        return float(np.abs(np.linalg.eigvalsh((delta + delta.conj().T) / 2)).sum() / 2)

    def hitting_time(self, rho, epsilon=EPSILON):
        coefficients = self.problem.coefficients(rho)
        if self.distance(coefficients, 0) <= epsilon:
            return 0.0
        upper = 1 / self.problem.gap
        for _ in range(40):
            if self.distance(coefficients, upper) <= epsilon:
                return float(brentq(lambda t: self.distance(coefficients, t) - epsilon,
                                    0, upper, xtol=1e-9, rtol=1e-10))
            upper *= 2
        raise RuntimeError("No hitting-time bracket")


def simple_states(problem):
    n, hx, hz, beta = problem.n, problem.hx, problem.hz, problem.beta
    field_angle = np.arctan2(hx, hz)
    angles = {"zero": np.zeros((n, 2)), "one": np.tile([np.pi, 0], (n, 1)),
              "plus": np.tile([np.pi/2, 0], (n, 1)),
              "minus": np.tile([np.pi/2, np.pi], (n, 1)),
              "field_aligned": np.tile([field_angle, 0], (n, 1))}
    states = {name: product_density(a) for name, a in angles.items()}
    states["maximally_mixed"] = np.eye(2**n) / 2**n
    states["balanced_zeros_ones"] = (states["zero"] + states["one"]) / 2
    local = expm(beta * (hx * PAULI["x"] + hz * PAULI["z"]))
    local /= np.trace(local)
    thermal = np.ones((1, 1), dtype=complex)
    for _ in range(n):
        thermal = np.kron(thermal, local)
    states["onsite_thermal"] = thermal
    return states, angles


def random_angles(rng, n):
    return np.column_stack([np.arccos(rng.uniform(-1, 1, n)), rng.uniform(-np.pi, np.pi, n)])


def bloch_vectors(angles):
    theta, phi = np.asarray(angles).T
    return np.column_stack([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])


def state_record(problem, evaluator, rho, horizons, angles=None):
    coeff = problem.coefficients(rho)
    # Include the entire gap eigenspace, not an arbitrary vector in a degeneracy.
    slow_mask = np.isclose(problem.decay_rates, problem.gap, rtol=1e-6, atol=1e-10)
    time_hit = evaluator.hitting_time(rho)
    result = {"t_epsilon": time_hit, "t_epsilon_1e3": evaluator.hitting_time(rho, 1e-3),
              "initial_trace_distance": trace_distance(rho, problem.gibbs),
              "spectral_loss": problem.spectral_loss(rho, horizons),
              "slowest_eigenspace_amplitude_squared": float(np.sum(np.abs(coeff[slow_mask])**2)),
              "trace_distance_at_tref": evaluator.distance(coeff, horizons[-1])}
    if angles is not None:
        result["angles_theta_phi"] = np.asarray(angles).tolist()
        result["bloch_vectors"] = bloch_vectors(angles).tolist()
    return result


def optimize_spectral(problem, evaluator, objective, starts, shared=False):
    """Same physical loss for shared2 and independent6 angle families."""
    runs = []
    start_clock = time.perf_counter()
    normalization = max(float(objective(torch.tensor(starts[0], dtype=torch.float64))), 4*EPSILON**2)

    def value_grad(flat):
        x = torch.tensor(flat, dtype=torch.float64, requires_grad=True)
        angles = x.reshape(1, 2).expand(problem.n, 2) if shared else x.reshape(problem.n, 2)
        loss = objective(angles) / normalization
        grad, = torch.autograd.grad(loss, x)
        return float(loss.detach()), grad.detach().numpy()

    for initial in starts:
        x0 = np.asarray(initial[0] if shared else initial).reshape(-1)
        result = minimize(value_grad, x0, jac=True, method="L-BFGS-B",
                          options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-8, "maxls": 40})
        angles = np.tile(result.x, (problem.n, 1)) if shared else result.x.reshape(problem.n, 2)
        rho = product_density(angles)
        runs.append({"success": bool(result.success), "message": str(result.message),
                     "iterations": int(result.nit), "evaluations": int(result.nfev),
                     "loss": float(objective(torch.tensor(angles, dtype=torch.float64))),
                     "t_epsilon": evaluator.hitting_time(rho), "angles": angles.tolist()})
    best_loss = min(range(len(runs)), key=lambda i: runs[i]["loss"])
    best_time = min(range(len(runs)), key=lambda i: runs[i]["t_epsilon"])
    return {"runs": runs, "best_loss_index": best_loss, "best_time_index": best_time,
            "seconds": time.perf_counter()-start_clock, "normalization": normalization}


def optimize_hitting(evaluator, starts, shared=False):
    """Separate target-metric refinement, so surrogate performance is visible."""
    runs = []
    start_clock = time.perf_counter()
    for angles0 in starts:
        reference = max(evaluator.hitting_time(product_density(angles0)), 1.0)
        def expand(flat):
            return np.tile(flat, (3, 1)) if shared else flat.reshape(3, 2)
        x0 = np.asarray(angles0[0] if shared else angles0).reshape(-1)
        result = minimize(lambda flat: evaluator.hitting_time(product_density(expand(flat))) / reference,
                          x0, method="Powell",
                          options={"maxiter": 100, "maxfev": 2400, "xtol": 1e-5, "ftol": 1e-7})
        angles = expand(result.x)
        runs.append({"success": bool(result.success), "message": str(result.message),
                     "iterations": int(result.nit), "evaluations": int(result.nfev),
                     "t_epsilon": evaluator.hitting_time(product_density(angles)),
                     "initial_t_epsilon": reference, "angles": angles.tolist()})
    return {"runs": runs, "seconds": time.perf_counter()-start_clock,
            "best_time_index": min(range(len(runs)), key=lambda i: runs[i]["t_epsilon"])}


def benchmark_case(index, parameters):
    started = time.perf_counter()
    hx, hz, beta = parameters
    problem = build_problem(n=3, hx=hx, hz=hz, beta=beta)
    evaluator = Evaluator(problem)
    rng = np.random.default_rng(SEED + index)
    simple, simple_angles = simple_states(problem)
    baseline_times = {name: evaluator.hitting_time(rho) for name, rho in simple.items()}
    best_simple = min(baseline_times, key=baseline_times.get)
    best_pure = min(simple_angles, key=baseline_times.get)
    tref = baseline_times[best_simple]
    if tref <= 0:
        raise RuntimeError("Baseline already meets tolerance; this instance needs separate treatment")
    horizons = tref * np.array([.5, .75, 1.])
    objective = SpectralObjective(problem, horizons)
    # Equal loss definition, different parameter counts; all budgets recorded.
    structured = list(simple_angles.values()) + [np.tile([.8, .5], (3, 1))]
    full_starts = structured + [random_angles(rng, 3) for _ in range(6)]
    shared_starts = structured + [np.tile(random_angles(rng, 1)[0], (3, 1)) for _ in range(4)]
    shared = optimize_spectral(problem, evaluator, objective, shared_starts, shared=True)
    full = optimize_spectral(problem, evaluator, objective, full_starts)
    shared_best = np.asarray(shared["runs"][shared["best_loss_index"]]["angles"])
    full_best = np.asarray(full["runs"][full["best_loss_index"]]["angles"])
    full_best_time = np.asarray(full["runs"][full["best_time_index"]]["angles"])
    randoms = [random_angles(rng, 3) for _ in range(64)]
    random_times = [evaluator.hitting_time(product_density(a)) for a in randoms]
    random_best = randoms[int(np.argmin(random_times))]
    shared_best_time = np.asarray(shared["runs"][shared["best_time_index"]]["angles"])
    shared_direct = optimize_hitting(evaluator, [shared_best, shared_best_time, simple_angles[best_pure]], shared=True)
    shared_direct_best = np.asarray(shared_direct["runs"][shared_direct["best_time_index"]]["angles"])
    direct = optimize_hitting(evaluator, [full_best, shared_direct_best, simple_angles[best_pure]])
    direct_best = np.asarray(direct["runs"][direct["best_time_index"]]["angles"])
    candidates = {"shared_spectral": shared_best, "full_spectral": full_best,
                  "shared_time_refined": shared_direct_best,
                  "full_spectral_best_time_start": full_best_time,
                  "random_best_of_64": random_best, "direct_time_refined": direct_best}
    records = {name: state_record(problem, evaluator, rho, horizons, simple_angles.get(name))
               for name, rho in simple.items()}
    records.update({name: state_record(problem, evaluator, product_density(a), horizons, a)
                    for name, a in candidates.items()})
    # Keep the best known achieved product, including baselines: never force a worse refinement.
    eligible = list(simple_angles) + list(candidates)
    best_name = min(eligible, key=lambda name: records[name]["t_epsilon"])
    best_angles = np.asarray(records[best_name]["angles_theta_phi"])
    rho_best = product_density(best_angles)
    time_best = records[best_name]["t_epsilon"]
    energy_best = problem.energy_vectors.conj().T @ rho_best @ problem.energy_vectors
    direct_e = (expm(time_best * problem.liouvillian) @ energy_best.reshape(-1)).reshape(8, 8)
    direct_state = problem.energy_vectors @ direct_e @ problem.energy_vectors.conj().T
    direct_distance = trace_distance(direct_state, problem.gibbs)
    verification = {"direct_expm_distance_at_reported_hitting_time": direct_distance,
                    "direct_vs_spectral_frobenius_error": float(np.linalg.norm(
                        direct_state-problem.evolve(rho_best, time_best)))}
    if abs(direct_distance-EPSILON) > 1e-7 or verification["direct_vs_spectral_frobenius_error"] > 1e-7:
        raise ArithmeticError("Independent best-state evolution check failed")
    result = {"case": index+1, "hx": hx, "hz": hz, "beta": beta,
              "diagnostics": problem.diagnostics, "horizons": horizons.tolist(),
              "horizon_reference_state": best_simple, "best_simple_pure": best_pure,
              "best_achieved_product": best_name, "states": records,
              "optimization": {"shared_spectral": shared, "full_spectral": full,
                               "shared_time_refinement": shared_direct,
                               "direct_time_refinement": direct,
                               "random_search": {"count": 64, "all_hitting_times": random_times}},
              "independent_verification": verification, "seconds": time.perf_counter()-started}
    print(f"Case {index+1}: hx={hx}, hz={hz}, beta={beta}: zero={baseline_times['zero']:.4f}, "
          f"best simple={tref:.4f} ({best_simple}), shared={records['shared_spectral']['t_epsilon']:.4f}, "
          f"shared refined={records['shared_time_refined']['t_epsilon']:.4f}, "
          f"spectral6={records['full_spectral']['t_epsilon']:.4f}, best={time_best:.4f}; "
          f"{result['seconds']:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=int, choices=range(1, 7), help="Run one case for diagnostics")
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.perf_counter()
    result = {"scope": "Exploratory n=3 achievable-control benchmark; no global optimum or NN claim",
              "seed": SEED, "epsilon": EPSILON, "n": 3,
              "generator": "open Ising J=1; Gaussian KMS; local XYZ/sqrt(3n)",
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "torch": torch.__version__},
              "cases": []}
    output = Path(__file__).parent / "results" / (
        f"benchmark_case_{args.case}.json" if args.case else "first_benchmark.json")
    output.parent.mkdir(exist_ok=True)
    for index, parameters in enumerate(CASES):
        if args.case is not None and index != args.case-1:
            continue
        result["cases"].append(benchmark_case(index, parameters))
        output.write_text(json.dumps(result, indent=2) + "\n")
    # Transfer each instance's best product to every other instance unchanged.
    # This is an in-sample diagnostic, not held-out learning evidence.
    states = [product_density(c["states"][c["best_achieved_product"]]["angles_theta_phi"])
              for c in result["cases"]]
    transfer = []
    for c in result["cases"]:
        evaluator = Evaluator(build_problem(n=3, hx=c["hx"], hz=c["hz"], beta=c["beta"]))
        transfer.append([evaluator.hitting_time(rho) for rho in states])
    result["fixed_state_transfer_times_rows_target_columns_source"] = transfer
    result["total_seconds"] = time.perf_counter()-started
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {output} ({result['total_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
