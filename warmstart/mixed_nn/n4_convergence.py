"""Full-system n4 trace-distance curves using the frozen mixed-size NN.

    python3 -m warmstart.mixed_nn.n4_convergence
    python3 -m warmstart.mixed_nn.n4_convergence --plot-only

One fixed default Hamiltonian, selected before evaluation; no retraining.
Random means 64 independent product states, uniform on each Bloch sphere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from .model import load_model, predict_angles
from ..physics import product_density, trace_distance
from ..patch_study.backend import build_problem
from ..patch_study.audit_results import local_operators


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/mixed_nn_n4_convergence_v1"
CHECKPOINT = ROOT / "runs/mixed_nn_v1/selected.pt"
CHECKPOINT_SHA = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"
# Editable experiment inputs. Use a new output directory for a new experiment.
PARAMETERS = {"hx": .6, "hz_sites": [.2]*4, "beta": .75, "J": 1.}
RANDOM_SEED = 2026111404
RANDOM_COUNT = 64
TIMES = np.linspace(0., 20., 401)
EPSILON = .01


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def energy_curve(problem, coefficients, times):
    transformed = (np.exp(-np.asarray(times)[:, None]*problem.decay_rates)*coefficients) @ problem.modes.T
    return np.diag(problem.gibbs_eigenvalues)[None] + problem.scale*transformed.reshape(-1, 16, 16)


def distance_curve(states, sigma):
    delta = states-sigma
    return np.abs(np.linalg.eigvalsh((delta+delta.conj().swapaxes(-1, -2))/2)).sum(axis=-1)/2


def independent_replay(initial_states, indices, hitting_times, problem, all_coefficients):
    """Independently rebuild complex GKLS action in the physical basis."""
    local, _ = local_operators(4)
    p = PARAMETERS
    hamiltonian = sum(-p["hx"]*local[i][0]-p["hz_sites"][i]*local[i][2] for i in range(4))
    hamiltonian -= sum(p["J"]*local[i][2]@local[i+1][2] for i in range(3))
    energies, vectors = np.linalg.eigh(hamiltonian)
    probabilities = np.exp(-p["beta"]*(energies-energies.min()))
    probabilities /= probabilities.sum()
    omega = p["beta"]*(energies[:, None]-energies[None, :])
    filtered = np.exp(-omega/4-omega**2/8)
    jumps = np.asarray([filtered*(vectors.conj().T@op@vectors)/np.sqrt(3.)
                        for site in local for op in site])
    adjoints = jumps.conj().swapaxes(-1, -2)
    correction = .5j*np.tanh(omega/4)*np.sum(adjoints@jumps, axis=0)
    jumps = vectors@jumps@vectors.conj().T
    adjoints = jumps.conj().swapaxes(-1, -2)
    correction = vectors@correction@vectors.conj().T
    square = np.sum(adjoints@jumps, axis=0)
    sigma = (vectors*probabilities)@vectors.conj().T

    def action(t, flat):
        rho = flat.reshape(16, 16)
        return (-1j*(correction@rho-rho@correction)
                + np.sum(jumps@rho@adjoints, axis=0)-(square@rho+rho@square)/2).reshape(-1)

    rows = []
    for index in indices:
        times = np.unique([0., 4., hitting_times[index], 20.])
        solution = solve_ivp(action, (0., float(times[-1])), initial_states[index].reshape(-1),
            t_eval=times, method="DOP853", rtol=2e-12, atol=2e-14)
        if not solution.success:
            raise ArithmeticError(solution.message)
        states = solution.y.T.reshape(-1, 16, 16)
        reference_energy = energy_curve(problem, all_coefficients[index], times)
        reference = problem.energy_vectors@reference_energy@problem.energy_vectors.conj().T
        disagreement = float(np.max(np.abs(states-reference)))
        hit_index = int(np.flatnonzero(times == hitting_times[index])[0])
        hit_error = abs(trace_distance(states[hit_index], sigma)-EPSILON)
        if max(disagreement, hit_error) > 1e-9:
            raise ArithmeticError("Independent complex physical-basis replay failed")
        rows.append({"state_index": index, "max_density_entry_error": disagreement,
                     "threshold_error": hit_error, "rhs_calls": solution.nfev})
    return {"method": "Independent full complex physical-basis GKLS reconstruction and DOP853 integration",
            "states": rows, "stationary_residual": float(np.linalg.norm(action(0., sigma.reshape(-1))))}


def render():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with np.load(OUT/"curves.npz") as data:
        times, distances = data["times"], data["trace_distances"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(9, 5.8))
    lo, median, hi = np.quantile(distances[3:], [.05, .5, .95], axis=0)
    ax.fill_between(times, lo, hi, color="#8E99A6", alpha=.28, label="Random product: 5–95% range")
    ax.plot(times, median, color="#626D79", lw=1.8, label="Random product: median")
    ax.plot(times, distances[1], color="#D55E00", lw=2.2, label="All zero")
    ax.plot(times, distances[2], color="#009E73", lw=2.2, label="Maximally mixed")
    ax.plot(times, distances[0], color="#0072B2", lw=2.6, label="Current NN")
    ax.axhline(EPSILON, color="black", ls=":", lw=1.2, label=r"Convergence threshold $D=0.01$")
    ax.set(yscale="log", xlim=(0, 20), ylim=(1e-5, 1.1),
           xlabel="Time (fixed per-site generator units)",
           ylabel=r"Global trace distance $D(\rho(t),\sigma_\beta)=\frac{1}{2}\|\rho(t)-\sigma_\beta\|_1$")
    ax.grid(alpha=.18, which="both")
    ax.legend(loc="upper right", frameon=True, framealpha=.95, fontsize=9)
    fig.suptitle("Four qubits: full-system convergence with the current NN", fontsize=14, y=.98)
    fig.text(.5, .92, r"$h_x=0.6$, $h_{z,i}=0.2$, $J=1$, $\beta=0.75$ · 64 random product preparations", ha="center", fontsize=10)
    fig.text(.5, .035, "Frozen mixed-size NN: n=4 is outside its training sizes. No patches and no retraining.\n"
             "Shading is variation among random initial states, not numerical uncertainty.", ha="center", fontsize=9)
    fig.subplots_adjust(top=.86, bottom=.19, left=.13, right=.97)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT/f"n4_global_convergence.{suffix}", dpi=190)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        render()
        return
    if OUT.exists():
        raise FileExistsError(f"Protecting existing results: {OUT}")
    import torch
    torch.set_num_threads(1)
    started = time.perf_counter()
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ArithmeticError("Frozen NN checkpoint changed")
    OUT.mkdir()
    write(OUT/"protocol.json", {"n": 4, "parameters": PARAMETERS,
        "selection": "Default interior Hamiltonian chosen before evaluation, not selected for performance",
        "nn": "Frozen current mixed-size selected model; n4 is extrapolation below training range",
        "checkpoint_sha256": CHECKPOINT_SHA, "random_seed": RANDOM_SEED,
        "random_count": RANDOM_COUNT, "random_distribution": "Independent uniform Bloch sphere at each site",
        "epsilon": EPSILON, "times": TIMES.tolist(), "rate_normalization": "per_site_xyz_over_sqrt3",
        "state_order": ["nn", "zero", "mixed"]+[f"random_{i:03d}" for i in range(RANDOM_COUNT)],
        "metric": "Full-system trace distance to the exact numerical Gibbs state",
        "patch_approximation": False, "retraining": False, "source_sha256": sha(__file__)})
    model, _ = load_model(CHECKPOINT)
    nn_angles = predict_angles(model, np.asarray([[PARAMETERS["hx"], *PARAMETERS["hz_sites"]]]),
                               allow_extrapolation=True)[0]
    rng = np.random.default_rng(RANDOM_SEED)
    random_theta = np.arccos(rng.uniform(-1., 1., (RANDOM_COUNT, 4)))
    random_phi = rng.uniform(0., 2*np.pi, (RANDOM_COUNT, 4))
    states = np.asarray([product_density(np.column_stack((nn_angles, np.zeros(4)))),
        product_density(np.zeros((4, 2))), np.eye(16)/16] +
        [product_density(np.column_stack((t, p))) for t, p in zip(random_theta, random_phi)])
    problem = build_problem(**PARAMETERS)
    sigma = np.diag(problem.gibbs_eigenvalues)
    coefficients = np.asarray([problem.coefficients(rho) for rho in states])
    distances, hitting_times = [], []
    checks = {"maximum_trace_error": 0., "maximum_hermiticity_error": 0.,
              "minimum_density_eigenvalue": 1., "maximum_distance_increase": 0., "maximum_initial_reconstruction_error": 0.}
    for index, c in enumerate(coefficients):
        evolved = energy_curve(problem, c, TIMES)
        hermitian = (evolved+evolved.conj().swapaxes(-1, -2))/2
        values = distance_curve(evolved, sigma)
        checks["maximum_trace_error"] = max(checks["maximum_trace_error"], float(np.max(np.abs(np.trace(evolved, axis1=1, axis2=2)-1))))
        checks["maximum_hermiticity_error"] = max(checks["maximum_hermiticity_error"], float(np.max(np.abs(evolved-evolved.conj().swapaxes(-1, -2)))))
        checks["minimum_density_eigenvalue"] = min(checks["minimum_density_eigenvalue"], float(np.linalg.eigvalsh(hermitian).min()))
        checks["maximum_distance_increase"] = max(checks["maximum_distance_increase"], float(np.diff(values).max()))
        expected_initial = problem.energy_vectors.conj().T@states[index]@problem.energy_vectors
        checks["maximum_initial_reconstruction_error"] = max(checks["maximum_initial_reconstruction_error"], float(np.max(np.abs(evolved[0]-expected_initial))))
        upper = float(TIMES[-1])
        def residual(t):
            return float(distance_curve(energy_curve(problem, c, [t]), sigma)[0]-EPSILON)
        while residual(upper) > 0 and upper < 128:
            upper *= 2
        hitting_times.append(float(brentq(residual, 0., upper, xtol=1e-11, rtol=1e-11)))
        distances.append(values)
    if max(checks["maximum_trace_error"], checks["maximum_hermiticity_error"],
           checks["maximum_distance_increase"], checks["maximum_initial_reconstruction_error"],
           -checks["minimum_density_eigenvalue"]) > 1e-9:
        raise ArithmeticError("Full trajectory physical checks failed")
    distances, hitting_times = np.asarray(distances), np.asarray(hitting_times)
    replay = independent_replay(states, [0, 1, 2, 3], hitting_times, problem, coefficients)
    if sha(CHECKPOINT) != CHECKPOINT_SHA:
        raise ArithmeticError("Checkpoint changed during evaluation")
    np.savez_compressed(OUT/"curves.npz", times=TIMES, trace_distances=distances,
        hitting_times=hitting_times, nn_angles=nn_angles, random_theta=random_theta,
        random_phi=random_phi, initial_states=states, gibbs=problem.gibbs)
    report = {"status": "completed", "parameters": PARAMETERS, "nn_angles": nn_angles.tolist(),
        "hitting_times": {"nn": float(hitting_times[0]), "zero": float(hitting_times[1]),
            "mixed": float(hitting_times[2]), "random_median": float(np.median(hitting_times[3:])),
            "random_min": float(hitting_times[3:].min()), "random_max": float(hitting_times[3:].max()),
            "random_q05_q95": np.quantile(hitting_times[3:], [.05, .95]).tolist()},
        "nn_faster_than_random_count": int(np.sum(hitting_times[0] < hitting_times[3:])),
        "physical_checks": checks, "generator_diagnostics": problem.diagnostics,
        "independent_replay": replay, "checkpoint_unchanged": True, "wall_seconds": time.perf_counter()-started,
        "scope": "One Hamiltonian at n4; full-system numerical trace distance; mixed-size NN used outside training sizes"}
    write(OUT/"summary.json", report)
    render()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
