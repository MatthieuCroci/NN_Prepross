"""Independent complex physical-basis GKLS replay of selected test results.

Run only after final evaluation is complete. This supplements, but never
modifies, frozen metrics. The representative case rule is fixed in advance:
largest NN/patch-reference and largest NN/RBF measured time ratios.
"""
from __future__ import annotations

import os
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp


ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def tensor_product(matrices):
    result = np.ones((1, 1), complex)
    for matrix in matrices:
        result = np.kron(result, matrix)
    return result


def construct(features, beta):
    """Dense Hilbert-space operators only; no Liouvillian or parent matrix."""
    n = len(features) - 1
    paulis = [np.array([[0., 1.], [1., 0.]], complex),
              np.array([[0., -1j], [1j, 0.]], complex),
              np.diag([1., -1.]).astype(complex)]
    local = [[tensor_product([paulis[axis] if j == site else np.eye(2) for j in range(n)])
              for axis in range(3)] for site in range(n)]
    observables = np.asarray([operator for site in local for operator in site]
                            + [local[i][a] @ local[i + 1][b]
                               for i in range(n - 1) for a in range(3) for b in range(3)])
    h = -sum(features[0] * local[i][0] + features[i + 1] * local[i][2] for i in range(n))
    h -= sum(local[i][2] @ local[i + 1][2] for i in range(n - 1))
    energy, unitary = np.linalg.eigh(h)
    probabilities = np.exp(-beta * (energy - energy.min()))
    probabilities /= probabilities.sum()
    sigma = (unitary * probabilities) @ unitary.conj().T
    difference = beta * (energy[:, None] - energy[None, :])
    filter_weights = np.exp(-difference / 4. - difference ** 2 / 8.)
    jumps_energy = np.asarray([filter_weights * (unitary.conj().T @ a @ unitary) / np.sqrt(3.)
                               for site in local for a in site])
    q_energy = np.sum(jumps_energy.conj().swapaxes(-1, -2) @ jumps_energy, axis=0)
    coherent_energy = .5j * np.tanh(difference / 4.) * q_energy
    coherent = unitary @ coherent_energy @ unitary.conj().T
    jumps = unitary @ jumps_energy @ unitary.conj().T
    adjoints = jumps.conj().swapaxes(-1, -2)
    squares = np.sum(adjoints @ jumps, axis=0)

    def generator(state):
        return (-1j * (coherent @ state - state @ coherent)
                + np.sum((jumps @ state) @ adjoints, axis=0)
                - (squares @ state + state @ squares) / 2.)

    stationarity = float(np.linalg.norm(generator(sigma)))
    require(stationarity < 1e-10, "Independent Gibbs stationarity failed")
    target = np.einsum("mij,ji->m", observables, sigma).real
    return generator, sigma, observables, target, stationarity


def replay_case(identifier, features, angles, times, expected_features, expected_target, methods, config):
    started = time.perf_counter()
    generator, sigma, observables, target, stationarity = construct(features, config["beta"])
    target_error = float(np.max(np.abs(target - expected_target)))
    require(target_error < 1e-10, "Independent Gibbs target differs")
    dimension = len(sigma)
    rows = []
    for label, theta, hitting, expected in zip(methods, angles, times, expected_features):
        ket = np.ones(1)
        for angle in theta:
            ket = np.kron(ket, [np.cos(angle / 2.), np.sin(angle / 2.)])
        initial = np.outer(ket, ket).astype(complex)
        half_width = 1e-4 * max(1., float(hitting))
        before, after = max(0., hitting - half_width), hitting + half_width
        query_times = np.unique([config["tau"], before, hitting, after])
        rhs_calls = 0

        def rhs(elapsed, vector):
            nonlocal rhs_calls
            rhs_calls += 1
            return generator(vector.reshape(dimension, dimension)).reshape(-1)

        solution = solve_ivp(rhs, (0., float(query_times.max())), initial.reshape(-1),
                             method="DOP853", t_eval=query_times, rtol=2e-12, atol=2e-14)
        require(solution.success, "Independent complex integration failed")
        states = solution.y.T.reshape(-1, dimension, dimension)
        distances = []
        hermiticity, trace_error, min_eigenvalue = 0., 0., 1.
        for state in states:
            hermiticity = max(hermiticity, float(np.linalg.norm(state - state.conj().T)))
            trace_error = max(trace_error, float(abs(np.trace(state) - 1.)))
            symmetric = (state + state.conj().T) / 2.
            min_eigenvalue = min(min_eigenvalue, float(np.linalg.eigvalsh(symmetric).min()))
            distances.append(float(np.abs(np.linalg.eigvalsh(symmetric - sigma)).sum() / 2.))
        require(hermiticity < 1e-8 and trace_error < 1e-8 and min_eigenvalue > -1e-8,
                "Independent integration violates physical-state checks")
        distances = np.asarray(distances)
        at = lambda t: int(np.flatnonzero(query_times == t)[0])
        endpoint = states[at(config["tau"])]
        moments = np.einsum("mij,ji->m", observables, endpoint).real
        feature_error = float(np.max(np.abs(moments - expected)))
        threshold_error = float(abs(distances[at(hitting)] - config["epsilon"]))
        require(feature_error < 1e-7 and threshold_error < 1e-7,
                "Independent endpoint or convergence threshold differs")
        require(distances[at(before)] > config["epsilon"] and distances[at(after)] < config["epsilon"],
                "Nearby times do not bracket the reported convergence threshold")
        rows.append({"method": str(label), "hitting_time": float(hitting),
                     "endpoint_feature_max_abs_error": feature_error, "threshold_residual": threshold_error,
                     "nearby_before_time": float(before), "nearby_before_distance": float(distances[at(before)]),
                     "nearby_after_time": float(after), "nearby_after_distance": float(distances[at(after)]),
                     "maximum_hermiticity_error": hermiticity, "maximum_trace_error": trace_error,
                     "minimum_density_eigenvalue": min_eigenvalue, "rhs_calls": rhs_calls})
    return {"id": str(identifier), "states": rows, "target_max_abs_error": target_error,
            "stationary_residual": stationarity, "wall_seconds": time.perf_counter() - started}


def audit(folder):
    folder = Path(folder)
    destination = folder / "independent_physics_audit.json"
    require(not destination.exists(), "Refusing to overwrite existing physical audit")
    manifest = read(folder / "manifest.json")
    require(manifest["status"] == "completed", "Final test must complete before replay")
    config = read(ROOT / "configs/patch_nn_n6_v1.json")
    canonical = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    require(canonical == manifest["config_sha256"], "Configuration differs from final test")
    require(config["n"] == 6 and config["J"] == 1. and config["rate_normalization"] == "per_site_xyz_over_sqrt3",
            "Unsupported independent replay normalization")
    hashes = {name: sha(folder / name) for name in ("predictions.npz", "times.npz", "selection.json", "prediction_freeze.json")}
    for name, digest in hashes.items():
        require(manifest["artifacts_sha256"][name] == digest, f"Frozen artifact differs: {name}")
    with np.load(folder / "predictions.npz", allow_pickle=False) as archive:
        predictions = {name: archive[name].copy() for name in archive.files}
    with np.load(folder / "times.npz", allow_pickle=False) as archive:
        measured = {name: archive[name].copy() for name in archive.files}
    require(np.array_equal(predictions["ids"], measured["ids"])
            and np.array_equal(predictions["methods"], measured["methods"]), "Prediction/time indexing differs")
    method_names = predictions["methods"].tolist()
    nn, rbf, teacher = [method_names.index(name) for name in ("nn", "rbf", "patch_teacher")]
    selected = sorted({int(np.argmax(measured["times"][:, nn] / measured["times"][:, teacher])),
                       int(np.argmax(measured["times"][:, nn] / measured["times"][:, rbf]))})
    indices = [nn, rbf, teacher]
    replay = [replay_case(predictions["ids"][i], predictions["features"][i], predictions["theta"][i, indices],
                         measured["times"][i, indices], predictions["full_features"][i, indices],
                         predictions["full_target"][i], [method_names[j] for j in indices], config) for i in selected]
    for name, digest in hashes.items():
        require(sha(folder / name) == digest, "Frozen artifact changed during audit")
    result = {"status": "passed", "all_checks_passed": True, "cases": replay,
              "case_selection_rule": "Largest NN/patch-reference and largest NN/RBF time ratios, deduplicated",
              "states_checked": sum(len(row["states"]) for row in replay),
              "equation": "Independent complex GKLS evolution in the physical spin basis",
              "solver": "DOP853", "rtol": 2e-12, "atol": 2e-14,
              "full_liouvillian_constructed": False, "full_liouvillian_diagonalized": False,
              "artifact_sha256": hashes, "manifest_sha256": sha(folder / "manifest.json"), "audit_source_sha256": sha(__file__),
              "scope": "Representative postrun numerical verification only; no predictions, metrics, baselines or labels changed."
              }
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(ROOT / "results/patch_nn_n6_v1"))
    args = parser.parse_args()
    result = audit(args.run)
    print(json.dumps({"status": result["status"], "states_checked": result["states_checked"],
                      "ids": [row["id"] for row in result["cases"]]}, indent=2))
