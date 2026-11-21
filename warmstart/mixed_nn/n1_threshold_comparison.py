"""Full single-qubit threshold comparison with the frozen current NN.

    python3 -m warmstart.mixed_nn.n1_threshold_comparison

The model can emit a one-site output, but n1 was never a training size.
No retraining, optimization, patch approximation or other-size run occurs.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .model import load_model, predict_angles
from .threshold_plot import render
from ..physics import product_density, PAULI
from ..patch_study.backend import build_problem

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"results/mixed_nn_n1_threshold_v1"
CHECKPOINT = ROOT/"runs/mixed_nn_v1/selected.pt"
EXPECTED = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"
PARAMETERS = {"hx": .6, "hz_sites": [.2], "beta": .75, "J": 1.}
EPSILON, RANDOM_COUNT, SEED = 1e-3, 64, 2026111411


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def curve(problem, coefficients, times):
    transformed = (np.exp(-np.asarray(times)[:, None]*problem.decay_rates)*coefficients)@problem.modes.T
    return np.diag(problem.gibbs_eigenvalues)[None]+problem.scale*transformed.reshape(-1, 2, 2)


def distance(states, target):
    delta = states-target
    return np.abs(np.linalg.eigvalsh((delta+delta.conj().swapaxes(-1, -2))/2)).sum(axis=-1)/2


def main():
    if OUT.exists():
        raise FileExistsError(f"Protecting existing experiment: {OUT}")
    import torch
    torch.set_num_threads(1)
    started = time.perf_counter()
    assert sha(CHECKPOINT) == EXPECTED
    OUT.mkdir()
    write(OUT/"protocol.json", {"n": 1, "parameters": PARAMETERS, "epsilon": EPSILON,
        "random_count": RANDOM_COUNT, "random_seed": SEED,
        "random_distribution": "Uniform Bloch sphere, no selected favourable random sample",
        "state_order": ["nn", "zero", "mixed"]+[f"random_{i:03d}" for i in range(RANDOM_COUNT)],
        "checkpoint_sha256": EXPECTED, "source_sha256": sha(__file__),
        "scope": "User's literal n=1 request; unvalidated size extrapolation; coupling J has no term for one site",
        "selection": "Same default fields as preceding plots, chosen before evaluating performance",
        "rate_normalization": "per_site_xyz_over_sqrt3", "retraining": False,
        "distance": "Full trace distance to the exact numerical one-qubit Gibbs state",
        "plot_horizon_rule": "Extend until all states cross 1e-3, then add 12 percent margin and round up to a multiple of 5",
        "patch_approximation": False})
    model, _ = load_model(CHECKPOINT)
    angles = predict_angles(model, np.asarray([[.6, .2]]), allow_extrapolation=True)[0]
    rng = np.random.default_rng(SEED)
    theta = np.arccos(rng.uniform(-1., 1., (RANDOM_COUNT, 1)))
    phi = rng.uniform(0., 2*np.pi, (RANDOM_COUNT, 1))
    states = np.asarray([product_density(np.column_stack((angles, np.zeros(1)))),
                        np.diag([1., 0.]), np.eye(2)/2]
        +[product_density(np.column_stack((t, p))) for t, p in zip(theta, phi)])
    problem = build_problem(**PARAMETERS)
    target = np.diag(problem.gibbs_eigenvalues)
    coefficients = np.asarray([problem.coefficients(state) for state in states])
    hitting = []
    for c in coefficients:
        def residual(t):
            return float(distance(curve(problem, c, [t]), target)[0]-EPSILON)
        upper = 1.
        while residual(upper) > 0 and upper < 128:
            upper *= 2
        hitting.append(float(brentq(residual, 0., upper, xtol=1e-12, rtol=1e-12)))
    hitting = np.asarray(hitting)
    horizon = float(5*np.ceil(1.12*hitting.max()/5))
    times = np.linspace(0., horizon, int(horizon*40)+1)
    values, checks, retained = [], [], []
    paulis = np.asarray([PAULI[a] for a in ["x", "y", "z"]])
    for index, c in enumerate(coefficients):
        matrices = curve(problem, c, times)
        physical = problem.energy_vectors@matrices@problem.energy_vectors.conj().T
        d = distance(matrices, target)
        # A one-qubit trace distance also equals half the Bloch-vector distance.
        bloch_delta = np.einsum("aij,tji->ta", paulis, physical-problem.gibbs).real
        bloch_error = float(np.max(np.abs(d-np.linalg.norm(bloch_delta, axis=1)/2)))
        row = {"state_index": index, "trace_error": float(np.max(np.abs(np.trace(matrices,axis1=1,axis2=2)-1))),
            "hermiticity_error": float(np.max(np.abs(matrices-matrices.conj().swapaxes(-1,-2)))),
            "minimum_eigenvalue": float(np.linalg.eigvalsh((matrices+matrices.conj().swapaxes(-1,-2))/2).min()),
            "maximum_distance_increase": float(max(0., np.diff(d).max())), "bloch_distance_error": bloch_error,
            "threshold_residual": abs(float(distance(curve(problem,c,[hitting[index]]),target)[0])-EPSILON)}
        if max(row["trace_error"],row["hermiticity_error"],-row["minimum_eigenvalue"],row["maximum_distance_increase"],
               row["bloch_distance_error"],row["threshold_residual"]) > 1e-10:
            raise ArithmeticError(f"Failed physical checks: {row}")
        values.append(d)
        checks.append(row)
        if index < 4:
            retained.append(physical)
    values = np.asarray(values)
    assert np.all(values[:, -1] < EPSILON)
    # Independent direct complex GKLS integration, without parent eigenmodes.
    jumps = problem.energy_vectors@problem.jumps@problem.energy_vectors.conj().T
    adjoints = jumps.conj().swapaxes(-1,-2)
    correction = problem.energy_vectors@problem.coherent@problem.energy_vectors.conj().T
    square = np.sum(adjoints@jumps,axis=0)
    def action(t, flat):
        rho = flat.reshape(2,2)
        return (-1j*(correction@rho-rho@correction)+np.sum(jumps@rho@adjoints,axis=0)
                -(square@rho+rho@square)/2).reshape(-1)
    replay = []
    for index in range(4):
        solution = solve_ivp(action, (0.,horizon), states[index].reshape(-1), t_eval=times,
                             method="DOP853",rtol=2e-12,atol=2e-14)
        if not solution.success:
            raise ArithmeticError(solution.message)
        error = float(np.max(np.abs(solution.y.T.reshape(-1,2,2)-retained[index])))
        assert error < 1e-10
        replay.append({"state_index":index,"max_density_entry_error":error})
    assert sha(CHECKPOINT) == EXPECTED
    np.savez_compressed(OUT/"curves.npz",times=times,trace_distances=values,hitting_times=hitting,
        nn_angles=angles,random_theta=theta,random_phi=phi,initial_states=states,gibbs=problem.gibbs)
    summary = {"status":"completed","parameters":PARAMETERS,"epsilon":EPSILON,"nn_angles":angles.tolist(),
        "hitting_times":{"nn":float(hitting[0]),"zero":float(hitting[1]),"mixed":float(hitting[2]),
            "random_median":float(np.median(hitting[3:])),"random_min":float(hitting[3:].min()),
            "random_max":float(hitting[3:].max()),"random_q05_q95":np.quantile(hitting[3:],[.05,.95]).tolist()},
        "nn_faster_than_random_count":int(np.sum(hitting[0]<hitting[3:])),"plot_horizon":horizon,
        "physical_checks":checks,"direct_ode_replays":replay,"generator_diagnostics":problem.diagnostics,
        "checkpoint_unchanged":True,"all_states_crossed_threshold":True,"wall_seconds":time.perf_counter()-started}
    write(OUT/"summary.json",summary)
    render(OUT)
    print(json.dumps({k:summary[k] for k in ["hitting_times","nn_faster_than_random_count","plot_horizon","wall_seconds"]},indent=2))


if __name__ == "__main__":
    main()
