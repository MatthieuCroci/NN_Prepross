"""Direct angle optimization with full-chain Gaussian KMS evolution at n=6 and 8."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .local_curves import projection_curve
from ..krylov_patch.backend import _pauli_energy, build_problem
from ..patch_study.backend import default_observable_specs


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/late_angle_exact_v1"
BETA, J = .75, 1.
LOSS_TIMES = np.array([4., 8., 12.])
TIMES = np.linspace(0., 60., 241)
THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-6)
EVALUATIONS_PER_START = 120
CASE_FIELDS = (.13, .26, .17, .28, .11, .22, .19, .29)
CASES = {f"n{n}_{kind}": (hx, hz) for n in (6, 8) for kind, hx, hz in (
    ("uniform", .6, (.2,) * n), ("inhomogeneous", .8, CASE_FIELDS[:n]),
)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def build_observable_cache(case, directory, fields=None):
    """Precompute e^{t L†}(O − <O>_Gibbs I) on the full chain at all loss times."""
    hx, hz = CASES[case] if fields is None else fields
    problem = build_problem(hx, hz, beta=BETA, J=J)
    specs = default_observable_specs(problem.n)
    d = 2 ** problem.n
    vectors = np.ascontiguousarray(problem.energy_vectors)
    diagonal = np.diag_indices(d)
    operators = np.empty((len(LOSS_TIMES), len(specs), d, d), dtype=np.float64)
    imaginary = np.zeros(len(specs), dtype=bool)
    diagnostics = []
    max_invariance_error = 0.
    started = perf_counter()
    for index, spec in enumerate(specs):
        observable = _pauli_energy(spec, problem.n, vectors)
        observable[diagonal] -= np.dot(observable[diagonal], problem.gibbs_eigenvalues)
        basis, coefficients, phase, diagnostic = projection_curve(problem, observable, LOSS_TIMES)
        evolved = (basis @ coefficients).T.reshape(-1, d, d) / problem.scale
        imaginary[index] = phase == 1j
        sign = -1 if imaginary[index] else 1
        evolved = (evolved + sign * evolved.swapaxes(-1, -2)) / 2
        operators[:, index] = evolved
        max_invariance_error = max(max_invariance_error,
                                   float(np.max(np.abs(evolved[:, diagonal[0], diagonal[1]]
                                                       @ problem.gibbs_eigenvalues))))
        diagnostics.append(diagnostic)
        if (index + 1) % 12 == 0 or index + 1 == len(specs):
            print(f"{case} exact observables {index+1}/{len(specs)} in {perf_counter()-started:.1f}s", flush=True)
    if max_invariance_error > 1e-9:
        raise ArithmeticError(f"Centered observables drift at Gibbs: {max_invariance_error:g}")
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{case}.npz"
    temporary = output.with_suffix(".pending.npz")
    np.savez(temporary, operators=operators, imaginary=imaginary, vectors=vectors, times=LOSS_TIMES,
             hx=hx, hz=hz, beta=BETA, J=J)
    temporary.replace(output)
    write_json(directory / f"{case}.json", {
        "n": problem.n, "full_chain": True, "pauli_count": len(specs),
        "max_observable_error_bound_estimate": max(item["max_error_bound_estimate"] for item in diagnostics),
        "max_lanczos_dimension": max(item["iterations"] for item in diagnostics),
        "max_thermal_centering_error": max_invariance_error,
        "seconds": perf_counter() - started,
    })


def load_observables(case, directory, fields=None):
    hx, hz = CASES[case] if fields is None else fields
    with np.load(directory / f"{case}.npz") as cache:
        if (float(cache["hx"]) != hx or float(cache["beta"]) != BETA or float(cache["J"]) != J
                or not np.array_equal(cache["hz"], hz) or not np.array_equal(cache["times"], LOSS_TIMES)):
            raise ValueError(f"Stale observable cache for {case}")
        vectors, imaginary = cache["vectors"], cache["imaginary"]
        raw = cache["operators"]
    expected_shape = (len(LOSS_TIMES), len(default_observable_specs(len(hz))), 2**len(hz), 2**len(hz))
    if raw.shape != expected_shape or imaginary.shape != (expected_shape[1],):
        raise ValueError(f"Invalid observable cache shape for {case}")
    operators = raw.astype(np.complex128)
    operators[:, imaginary] *= 1j
    return operators, vectors, imaginary


def setup_losses(operators, vectors, imaginary):
    from .late_exact_optimize import ProductLoss

    times_count, observable_count, d, _ = operators.shape
    # |0...0> has energy-basis ket equal to the first row of the eigenvectors.
    zero_ket = vectors[0]
    zero = np.einsum("tkij,i,j->tk", operators, zero_ket, zero_ket, optimize=True).real
    mixed = np.trace(operators, axis1=-1, axis2=-2).real / d
    direction = zero[-1] - mixed[-1]
    direction[imaginary] = 0.
    direction /= np.linalg.norm(direction)
    zero_projection = float(direction @ zero[-1])
    zero_norms = np.linalg.norm(zero, axis=1)
    if min(np.min(zero_norms), abs(zero_projection)) < 1e-8:
        raise ArithmeticError("Baseline differences are too small to normalize the late objective")
    early = ProductLoss(operators[0], np.zeros(observable_count),
                        np.full(observable_count, 1 / zero_norms[0]**2), energy_vectors=vectors)
    stacked = np.empty((times_count * observable_count + 1, d, d), dtype=operators.dtype)
    stacked[:-1] = operators.reshape(-1, d, d)
    stacked[-1] = np.tensordot(direction, operators[-1], axes=1)
    # Equal contributions from the three normalized RMS terms and the slow probe.
    weights = np.r_[np.repeat(1 / zero_norms**2, observable_count), 1 / zero_projection**2] / 4
    late = ProductLoss(stacked, np.zeros(len(stacked)), weights, energy_vectors=vectors)
    diagnostics = {"zero_local_rms": (zero_norms / np.sqrt(observable_count)).tolist(),
                   "zero_slow_projection_at_t12": zero_projection,
                   "normalized_slow_direction": direction.tolist()}
    return early, late, direction, diagnostics


def mode_record(dynamics, modes, rho):
    weighted = dynamics.weighted_residual(rho)
    coordinates = []
    for name, sector in modes.items():
        for rate, residual, amplitude in zip(sector.rates, sector.residuals, sector.coefficients(weighted)):
            coordinates.append(dict(sector=name, decay_rate=float(rate), coefficient=float(amplitude),
                                    eigen_residual=float(residual)))
    coordinates.sort(key=lambda item: item["decay_rate"])
    gap = coordinates[0]["decay_rate"]
    slow = [mode for mode in coordinates if abs(mode["decay_rate"]-gap) <= 1e-8]
    if any(sector.rates[-1] <= gap + 1e-8 for sector in modes.values()):
        raise ArithmeticError("Retrieved modes may not cover the entire gap eigenspace")
    return dict(gap=gap, slow_subspace_dimension=len(slow),
                slow_overlap=float(np.linalg.norm([mode["coefficient"] for mode in slow])),
                modes=coordinates)


def run_case(case, cache, out, replay):
    from .late_exact_dynamics import build_exact_dynamics
    from .late_exact_optimize import make_starts, optimize
    from ..physics import product_density

    started = perf_counter()
    hx, hz = CASES[case]
    n = len(hz)
    dynamics = build_exact_dynamics(hx, hz, beta=BETA, J=J)
    operators, vectors, imaginary = load_observables(case, cache)
    early, late, direction, loss_diagnostics = setup_losses(operators, vectors, imaginary)
    field_theta = np.arctan2(hx, hz)
    seed = 20261117 + list(CASES).index(case)
    starts = make_starts(field_theta, seed, vary_phi=False)
    results = {}
    for key, loss in (("theta_t4", early), ("theta_late", late), ("theta_phi_late", late)):
        vary_phi = key == "theta_phi_late"
        initial = (make_starts(field_theta, seed, vary_phi=True, nested=results["theta_late"].angles)
                   if vary_phi else starts)
        if len(initial) != len(starts):
            raise ArithmeticError("Optimization arms have different restart counts")
        fit = optimize(loss, initial, vary_phi=vary_phi, max_evaluations=EVALUATIONS_PER_START)
        results[key] = fit
        print(f"{case} {key}: loss={fit.loss:.7g}, evals={fit.evaluations}, "
              f"elapsed={perf_counter()-started:.1f}s", flush=True)

    modes = dynamics.slow_modes(count=4)
    curves, records = {}, {}
    for key, fit in results.items():
        rho = product_density(fit.angles)
        energy_density = vectors.T @ rho @ vectors
        residual = np.einsum("tkij,ji->tk", operators, energy_density, optimize=True)
        if np.max(np.abs(residual.imag)) > 1e-8:
            raise ArithmeticError("Hermitian observable expectation has an imaginary component")
        trajectory = dynamics.trajectory(rho, TIMES, THRESHOLDS,
                                         check_replay=replay and key == "theta_phi_late")
        curves[key] = trajectory["distances"].tolist()
        records[key] = dict(angles_rad=fit.angles.tolist(), optimized_loss=float(fit.loss),
                            winning_start=fit.winning_start, evaluations=fit.evaluations,
                            restarts=fit.runs, optimization_seconds=fit.seconds,
                            local_rms=np.sqrt(np.mean(residual.real**2, axis=1)).tolist(),
                            slow_proxy_at_t12=float(direction @ residual.real[-1]),
                            **mode_record(dynamics, modes, rho),
                            hitting_times={f"{eps:g}": t for eps, t in trajectory["hitting_times"].items()},
                            trajectory_diagnostics=trajectory["diagnostics"])
        print(f"{case} {key}: overlap={records[key]['slow_overlap']:.7g}, "
              f"times={records[key]['hitting_times']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{case}.json", dict(id=case, n=n, hx=hx, hz_sites=hz, beta=BETA, J=J,
               times=TIMES.tolist(), curves=curves, results=records, loss_times=LOSS_TIMES.tolist(),
               restart_count=len(starts), max_evaluations_per_restart=EVALUATIONS_PER_START,
               optimization_seed=seed, loss_diagnostics=loss_diagnostics,
               cache_diagnostics=json.loads((cache / f"{case}.json").read_text()),
               exact_dynamics_diagnostics=dynamics.diagnostics, seconds=perf_counter()-started))


def render_cases(out):
    from .late_exact_plot import render

    cases = [json.loads((out / f"{case}.json").read_text()) for case in CASES]
    render(out, cases)
    write_json(out / "summary.json", {
        "beta": BETA, "J": J, "thresholds": THRESHOLDS,
        "overlap_definition": "Frobenius norm of the projection of S^-1(rho0 - Gibbs) onto the "
                              "lowest nonzero eigenspace of -S^-1 L S, with S(X)=Gibbs^1/4 X Gibbs^1/4",
        "loss_definition": "Early is t=4 squared local RMS divided by the all-zero value. "
                           "Late is the mean of four terms: the analogous normalized RMS squared at "
                           "t=4,8,12 and the squared t=12 baseline-direction projection normalized "
                           "by its all-zero value squared.",
        "cases": [{
            "id": case["id"], "n": case["n"], "hx": case["hx"], "hz_sites": case["hz_sites"],
            "results_file": case["id"] + ".json",
            "results": {key: {name: row[name] for name in ("gap", "slow_subspace_dimension",
                        "slow_overlap", "hitting_times", "angles_rad", "winning_start", "evaluations",
                        "local_rms", "slow_proxy_at_t12", "trajectory_diagnostics")}
                        for key, row in case["results"].items()},
        } for case in cases],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--cache", type=Path, default=OUT / "cache")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stage", choices=("cache", "run", "plot"), default="cache")
    parser.add_argument("--replay", action="store_true", help="Independently replay the two-angle trajectory")
    args = parser.parse_args()
    if args.stage == "plot":
        render_cases(args.out)
        return
    if args.case is None:
        parser.error("--case is required for cache and run stages")
    if args.stage == "cache":
        build_observable_cache(args.case, args.cache)
    else:
        run_case(args.case, args.cache, args.out, args.replay)


if __name__ == "__main__":
    main()
