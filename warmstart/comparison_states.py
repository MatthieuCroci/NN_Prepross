"""Fixed, inexpensive state-preparation comparisons for the n=3 study.

These recipes depend only on Hamiltonian parameters and temperature. They do
not construct a Lindbladian, use its spectrum, or evaluate relaxation times.
The interacting mean-field recipe matches the frozen teacher's seven-start
product-energy baseline; it is not optimized against the held-out time objective.
"""

from numbers import Integral

import numpy as np
from scipy.optimize import minimize

from .physics import product_density


def _wrap(theta):
    return float((float(theta) + np.pi) % (2 * np.pi) - np.pi)


def _product_energy_gradient(theta, hx, hz):
    """Open-chain J=1 Ising expectation and derivative for real product states."""
    sine, cosine = np.sin(theta), np.cos(theta)
    energy = -np.dot(cosine[:-1], cosine[1:]) - hx * sine.sum() - hz * cosine.sum()
    neighbors = np.r_[0.0, cosine[:-1]] + np.r_[cosine[1:], 0.0]
    gradient = sine * (neighbors + hz) - hx * cosine
    return float(energy), gradient


def _interacting_meanfield(n, hx, hz, seed):
    field_angle = np.arctan2(hx, hz)
    degree = np.full(n, 2.0)
    degree[0] -= 1
    degree[-1] -= 1
    rng = np.random.default_rng(seed)
    starts = [np.zeros(n), np.full(n, np.pi), np.full(n, np.pi / 2),
              np.full(n, field_angle), np.arctan2(hx, hz + degree),
              rng.uniform(-np.pi, np.pi, n), rng.uniform(-np.pi, np.pi, n)]
    runs = []
    for initial in starts:
        result = minimize(_product_energy_gradient, initial, args=(hx, hz), jac=True,
                          method="L-BFGS-B",
                          options={"maxiter": 300, "ftol": 1e-13, "gtol": 1e-9})
        initial_energy = _product_energy_gradient(initial, hx, hz)[0]
        theta = result.x if np.isfinite(result.fun) and result.fun <= initial_energy else initial
        theta = np.array([_wrap(angle) for angle in theta])
        runs.append({"angles": theta.tolist(),
                     "energy": _product_energy_gradient(theta, hx, hz)[0],
                     "initial_energy": initial_energy, "success": bool(result.success),
                     "message": str(result.message), "evaluations": int(result.nfev)})
    converged = any(run["success"] for run in runs)
    if not converged:
        raise ArithmeticError("No interacting mean-field baseline optimization converged")
    best = min(runs, key=lambda run: run["energy"])
    angles = np.column_stack([best["angles"], np.zeros(n)])
    return {
        "rho": product_density(angles), "category": "pure",
        # This labels the allowed baseline family, not whether one selected
        # state happens to have identical angles on every site.
        "within_shared_ry_ansatz": False, "angles": angles.tolist(),
        "details": {
            "method": "seven_start_individual_Ry_product_energy_minimization",
            "objective": "product_energy_including_nearest_neighbor_ZZ",
            "coupling_J": 1.0, "seed": int(seed),
            "global_optimum_certified": False,
            "sampler_information_used": False, "relaxation_time_objective_used": False,
            "at_least_one_optimizer_converged": converged,
            "energy": best["energy"], "polar_angles": best["angles"], "runs": runs,
        },
    }


def make_simple_states(features, n=3, meanfield_seed=20261114):
    """Return fixed state recipes for [hx/J, hz/J, beta*J], with J=1.

    Each record contains ``rho``, ``category`` and ``within_shared_ry_ansatz``.
    Pure preparations also include an (n,2) list of (Ry,Rz) angles, matching
    ``product_density``'s (theta,phi) convention. Mixed states are distinct
    practical competitors outside the permitted unitary pure-state ansatz.
    The returned matrices are newly allocated; no data files are read or written.
    """
    if np.iscomplexobj(features):
        raise ValueError("features must be real")
    try:
        features = np.asarray(features, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("features must be a finite length-three vector") from exc
    if features.shape != (3,) or not np.isfinite(features).all():
        raise ValueError("features must have shape (3,) and be finite")
    hx, hz, beta = (float(value) for value in features)
    if beta <= 0:
        raise ValueError("beta_J must be strictly positive")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or not 1 <= n <= 5:
        raise ValueError("This dense comparison reference supports integer 1 <= n <= 5")
    if (isinstance(meanfield_seed, (bool, np.bool_))
            or not isinstance(meanfield_seed, Integral) or meanfield_seed < 0):
        raise ValueError("meanfield_seed must be a nonnegative integer")
    n, meanfield_seed = int(n), int(meanfield_seed)
    field_angle = float(np.arctan2(hx, hz))
    records = {}
    for name, theta in [("zero", 0.0), ("plus", np.pi / 2),
                        ("one", np.pi), ("field_aligned", field_angle)]:
        theta = _wrap(theta)
        angles = np.tile([theta, 0.0], (n, 1))
        records[name] = {
            "rho": product_density(angles), "category": "pure",
            "within_shared_ry_ansatz": True, "theta": theta,
            "angles": angles.tolist(),
            "details": {"method": "shared_Ry_from_all_zero",
                        "sampler_information_used": False},
        }
    dimension = 2 ** n
    records["maximally_mixed"] = {
        "rho": np.eye(dimension, dtype=complex) / dimension,
        "category": "mixed", "within_shared_ry_ansatz": False,
        "details": {"method": "independent_uniform_classical_bit_mixture"},
    }
    field_norm = float(np.hypot(hx, hz))
    local = np.eye(2, dtype=complex) / 2
    if field_norm > 0:
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        z = np.diag([1.0, -1.0])
        local += np.tanh(beta * field_norm) * (hx * x + hz * z) / (2 * field_norm)
    thermal = np.ones((1, 1), dtype=complex)
    for _ in range(n):
        thermal = np.kron(thermal, local)
    records["onsite_thermal"] = {
        "rho": thermal, "category": "mixed", "within_shared_ry_ansatz": False,
        "details": {"method": "product_of_onsite_thermal_states",
                    "onsite_hamiltonian": "-hx*X-hz*Z", "ZZ_interactions_included": False},
    }
    records["balanced_zeros_ones"] = {
        "rho": (records["zero"]["rho"] + records["one"]["rho"]) / 2,
        "category": "mixed", "within_shared_ry_ansatz": False,
        "details": {"method": "equal_classical_mixture_of_all_zero_and_all_one",
                    "coherent_superposition": False},
    }
    records["interacting_meanfield"] = _interacting_meanfield(n, hx, hz, meanfield_seed)
    for name, record in records.items():
        rho = record["rho"]
        if (not np.isfinite(rho).all() or abs(np.trace(rho) - 1) > 1e-10
                or np.linalg.norm(rho - rho.conj().T) > 1e-10
                or np.linalg.eigvalsh(rho).min() < -1e-10):
            raise ArithmeticError("Invalid comparison density matrix: " + name)
    return records
