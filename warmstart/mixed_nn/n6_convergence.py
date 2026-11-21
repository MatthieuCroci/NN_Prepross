"""Full six-qubit density-matrix dynamics with the frozen current NN.

    python3 -m warmstart.mixed_nn.n6_convergence

Direct complex GKLS integration avoids building the 4096-by-4096 generator.
All plotted distances are to the full numerical Gibbs state, with no patches.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp

from .model import load_model, predict_angles
from .full_convergence_plots import render
from ..physics import product_density
from ..krylov_patch.backend import build_problem
from ..patch_study.audit_results import local_operators

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/mixed_nn_n6_convergence_v1"
CHECKPOINT = ROOT/"runs/mixed_nn_v1/selected.pt"
CHECKPOINT_SHA = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"
PARAMETERS = {"hx": .6, "hz_sites": [.2]*6, "beta": .75, "J": 1.}
TIMES = np.linspace(0., 20., 401)
RANDOM_COUNT, RANDOM_SEED, EPSILON = 64, 2026111406, .01


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def distances(states, target):
    delta = states-target
    return np.abs(np.linalg.eigvalsh((delta+delta.conj().swapaxes(-1, -2))/2)).sum(axis=-1)/2


def replay(initial_states, samples, hitting_times):
    """Independent complex physical-basis reconstruction for four preparations."""
    p, n, d = PARAMETERS, 6, 64
    local, _ = local_operators(n)
    hamiltonian = sum(-p["hx"]*local[i][0]-p["hz_sites"][i]*local[i][2] for i in range(n))
    hamiltonian -= sum(p["J"]*local[i][2]@local[i+1][2] for i in range(n-1))
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-p["beta"]*(energies-energies.min()))
    probabilities /= probabilities.sum()
    omega = p["beta"]*(energies[:, None]-energies[None, :])
    filtered = np.exp(-omega/4-omega**2/8)
    jumps = np.asarray([filtered*(vectors.conj().T@op@vectors)/np.sqrt(3.)
                        for site in local for op in site])
    square = np.sum(jumps.conj().swapaxes(-1, -2)@jumps, axis=0)
    correction = .5j*np.tanh(omega/4)*square
    jumps = vectors@jumps@vectors.conj().T
    adjoints = jumps.conj().swapaxes(-1, -2)
    correction = vectors@correction@vectors.conj().T
    square = np.sum(adjoints@jumps, axis=0)
    sigma = (vectors*probabilities)@vectors.conj().T

    def action(t, flat):
        rho = flat.reshape(d, d)
        return (-1j*(correction@rho-rho@correction)+np.sum(jumps@rho@adjoints, axis=0)
                -(square@rho+rho@square)/2).reshape(-1)

    records = []
    for index in [0, 1, 2, 3]:
        t = np.unique([4., hitting_times[index], 20.])
        solution = solve_ivp(action, (0., float(t[-1])), initial_states[index].reshape(-1),
            t_eval=t, method="DOP853", rtol=2e-12, atol=2e-14)
        if not solution.success:
            raise ArithmeticError(solution.message)
        matrices = solution.y.T.reshape(-1, d, d)
        fixed_indices = [int(np.flatnonzero(t == x)[0]) for x in [4., 20.]]
        density_error = float(np.max(np.abs(matrices[fixed_indices]-samples[index])))
        hit_index = int(np.flatnonzero(t == hitting_times[index])[0])
        hit_error = abs(float(distances(matrices[hit_index:hit_index+1], sigma)[0])-EPSILON)
        if max(density_error, hit_error) > 1e-8:
            raise ArithmeticError("Independent physical-basis replay failed")
        records.append({"state_index": index, "max_density_entry_error": density_error,
                        "threshold_residual": hit_error, "rhs_calls": solution.nfev})
    return {"method": "Independent complex physical-basis GKLS construction; tighter DOP853 tolerances",
            "states": records, "stationary_residual": float(np.linalg.norm(action(0., sigma.reshape(-1))))}


def main():
    if OUT.exists():
        raise FileExistsError(f"Protecting completed or partial experiment {OUT}")
    import torch
    torch.set_num_threads(1)
    started = time.perf_counter()
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ArithmeticError("Frozen checkpoint changed")
    OUT.mkdir()
    write(OUT/"protocol.json", {"n": 6, "parameters": PARAMETERS,
        "nn": "Frozen current mixed-size NN; size6 was included in training",
        "checkpoint_sha256": CHECKPOINT_SHA, "random_seed": RANDOM_SEED,
        "random_count": RANDOM_COUNT, "random_distribution": "Independent uniform Bloch sphere per site",
        "epsilon": EPSILON, "times": TIMES.tolist(), "rate_normalization": "per_site_xyz_over_sqrt3",
        "state_order": ["nn", "zero", "mixed"]+[f"random_{i:03d}" for i in range(RANDOM_COUNT)],
        "metric": "Full-system trace distance to the full numerical Gibbs state",
        "solver": {"method": "DOP853", "rtol": 2e-11, "atol": 2e-13,
            "representation": "Hermitian subspace: symmetrize initial matrix and GKLS derivative to remove roundoff skew",
            "plot_horizon": 20., "maximum_hitting_horizon": 80.},
        "patch_approximation": False, "full_liouvillian_constructed": False,
        "retraining": False, "source_sha256": sha(__file__),
        "selection": "Same default fields as the n4 comparison, fixed before this test"})
    model, _ = load_model(CHECKPOINT)
    angles = predict_angles(model, np.asarray([[PARAMETERS["hx"], *PARAMETERS["hz_sites"]]]))[0]
    rng = np.random.default_rng(RANDOM_SEED)
    random_theta = np.arccos(rng.uniform(-1., 1., (RANDOM_COUNT, 6)))
    random_phi = rng.uniform(0., 2*np.pi, (RANDOM_COUNT, 6))
    states = np.asarray([product_density(np.column_stack((angles, np.zeros(6)))),
        product_density(np.zeros((6, 2))), np.eye(64)/64] +
        [product_density(np.column_stack((t, p))) for t, p in zip(random_theta, random_phi)])
    problem = build_problem(**PARAMETERS)
    d, target = 64, np.diag(problem.gibbs_eigenvalues)

    def action(t, flat):
        result = problem.liouvillian_action(flat.reshape(d, d))
        # L maps Hermitian matrices to Hermitian matrices exactly. Preserve
        # this linear physical subspace instead of integrating roundoff skew.
        return ((result+result.conj().T)/2).reshape(-1)

    def crossing(t, flat):
        return float(distances(flat.reshape(1, d, d), target)[0]-EPSILON)
    crossing.direction, crossing.terminal = -1, False
    curves, hitting_times, diagnostics, replay_samples = [], [], [], []
    for index, rho in enumerate(states):
        before = time.perf_counter()
        initial = problem.energy_vectors.T@rho@problem.energy_vectors
        initial = (initial+initial.conj().T)/2
        if index < 3:
            if np.max(np.abs(initial.imag)) > 1e-14:
                raise ArithmeticError("Unexpected phase in real preparation")
            initial = initial.real
        crossing.terminal = False
        solved = solve_ivp(action, (0., 20.), initial.reshape(-1), t_eval=TIMES,
            events=crossing, method="DOP853", rtol=2e-11, atol=2e-13)
        if not solved.success:
            raise ArithmeticError(f"Trajectory {index} failed: {solved.message}")
        terminal = solved
        extra_calls, extensions = 0, []
        crossing.terminal = True
        while not len(terminal.t_events[0]) and terminal.t[-1] < 80.:
            left = float(terminal.t[-1])
            terminal = solve_ivp(action, (left, min(2*left, 80.)), terminal.y[:, -1],
                events=crossing, method="DOP853", rtol=2e-11, atol=2e-13)
            if not terminal.success:
                raise ArithmeticError(f"Trajectory {index} extension failed")
            extra_calls += terminal.nfev
            extensions.append([left, float(terminal.t[-1])])
        if not len(terminal.t_events[0]):
            raise ArithmeticError(f"Trajectory {index} did not reach epsilon by t=80")
        matrices = solved.y.T.reshape(-1, d, d)
        hermitian = (matrices+matrices.conj().swapaxes(-1, -2))/2
        values = distances(matrices, target)
        hit = float(terminal.t_events[0][0])
        hit_state = terminal.y_events[0][0].reshape(d, d)
        row = {"state_index": index, "wall_seconds": time.perf_counter()-before,
            "rhs_calls": solved.nfev+extra_calls, "extensions_for_hitting_time": extensions,
            "maximum_trace_error": float(np.max(np.abs(np.trace(matrices, axis1=1, axis2=2)-1))),
            "maximum_hermiticity_error": float(np.max(np.abs(matrices-matrices.conj().swapaxes(-1, -2)))),
            "minimum_density_eigenvalue": float(np.linalg.eigvalsh(hermitian).min()),
            "maximum_distance_increase": float(max(0., np.diff(values).max())),
            "threshold_residual": abs(float(distances(hit_state[None], target)[0])-EPSILON),
            "hit_state_trace_error": float(abs(np.trace(hit_state)-1)),
            "hit_state_hermiticity_error": float(np.max(np.abs(hit_state-hit_state.conj().T))),
            "hit_state_minimum_eigenvalue": float(np.linalg.eigvalsh((hit_state+hit_state.conj().T)/2).min())}
        if max(row["maximum_trace_error"], row["maximum_hermiticity_error"],
               row["maximum_distance_increase"], row["threshold_residual"], -row["minimum_density_eigenvalue"],
               row["hit_state_trace_error"], row["hit_state_hermiticity_error"], -row["hit_state_minimum_eigenvalue"]) > 1e-8:
            write(OUT/"failure.json", row)
            raise ArithmeticError(f"Trajectory {index} failed physical validation: {row}")
        if index < 4:
            chosen = matrices[[int(np.flatnonzero(TIMES == x)[0]) for x in (4., 20.)]]
            replay_samples.append(problem.energy_vectors@chosen@problem.energy_vectors.T)
        curves.append(values)
        hitting_times.append(hit)
        diagnostics.append(row)
        if index < 3 or (index+1) % 8 == 0 or index == len(states)-1:
            print(f"n6: {index+1}/{len(states)} complete; latest t_epsilon={hit:.6f}", flush=True)
    replay_report = replay(states, replay_samples, hitting_times)
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ArithmeticError("Frozen checkpoint changed during evaluation")
    curves, hitting_times = np.asarray(curves), np.asarray(hitting_times)
    np.savez_compressed(OUT/"curves.npz", times=TIMES, trace_distances=curves,
        hitting_times=hitting_times, nn_angles=angles, random_theta=random_theta,
        random_phi=random_phi, initial_states=states,
        gibbs=(problem.energy_vectors*problem.gibbs_eigenvalues)@problem.energy_vectors.T)
    summary = {"status": "completed", "parameters": PARAMETERS, "nn_angles": angles.tolist(),
        "hitting_times": {"nn": float(hitting_times[0]), "zero": float(hitting_times[1]),
            "mixed": float(hitting_times[2]), "random_median": float(np.median(hitting_times[3:])),
            "random_min": float(hitting_times[3:].min()), "random_max": float(hitting_times[3:].max()),
            "random_q05_q95": np.quantile(hitting_times[3:], [.05,.95]).tolist()},
        "nn_faster_than_random_count": int(np.sum(hitting_times[0] < hitting_times[3:])),
        "all_67_trajectories_passed": True, "physical_checks": diagnostics,
        "generator_diagnostics": problem.diagnostics, "independent_replay": replay_report,
        "checkpoint_unchanged": True, "wall_seconds": time.perf_counter()-started,
        "scope": "One n6 Hamiltonian; full-system numerical evolution and trace distance; no patches"}
    write(OUT/"summary.json", summary)
    render(OUT)
    print(json.dumps({k: summary[k] for k in ["hitting_times", "nn_faster_than_random_count", "wall_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
