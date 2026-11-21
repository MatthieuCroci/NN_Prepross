"""Select a shared rotation using a tensor-network probe, then score on exact n=6 dynamics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq

from .late_angle_test import (BETA, J, ROOT, TIMES, build_observable_cache, load_observables,
                              mode_record, setup_losses, write_json)
from .late_exact_optimize import make_starts, optimize


OUT = ROOT / "results/shared_shift_n6_v1"
SEED = 2026111703
N = 6
RADIUS = .05
PROBE_TIMES = (20., 24., 28., 32.)
THRESHOLDS = (1e-3, 1e-4, 1e-6)
TAIL_WINDOW = (22., 32.)
PROBE_SETTINGS = {
    "coarse": dict(width=5, dt=.25, bond=24, cutoff=1e-14),
    "refined": dict(width=5, dt=.125, bond=32, cutoff=1e-16),
}


def fresh_cases():
    rng = np.random.default_rng(SEED)
    return {f"fresh_{i+1}": (hx, tuple(np.round(rng.uniform(.1, .3, N), 6)))
            for i, hx in enumerate((.35, .52, .74, .92))}


CASES = fresh_cases()


def shifted(angles, delta):
    result = angles.copy()
    result[:, 0] += delta
    return result


def closest_root(signed):
    """Search the fixed interval symmetrically and keep the smallest shift."""
    grid = np.linspace(-RADIUS, RADIUS, 21)
    values = [float(signed(x)) for x in grid]
    roots = [x for x, value in zip(grid, values) if value == 0.]
    for lo, hi, left, right in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if left * right < 0.:
            roots.append(brentq(signed, lo, hi, xtol=1e-14, rtol=1e-14))
    return float(min(roots, key=lambda x: (abs(x), x))) if roots else None


def differences(probe, theta):
    return -np.diff(probe.values(theta))


def select_shift(hx, hz, angles):
    from .shared_shift_probe import MagnetizationProbe

    theta = angles[:, 0]
    diagnostics = {}
    signals = {}
    for name, options in PROBE_SETTINGS.items():
        probe = MagnetizationProbe(hx, hz, times=PROBE_TIMES, **options)
        normalization = differences(probe, np.zeros(N)) + np.diff(probe.mixed_values())
        if np.any(np.abs(normalization) < 1e-6):
            return 0., "weak_zero_vs_mixed_signal", diagnostics
        signals[name] = (probe, normalization)
        diagnostics[name] = {"zero_minus_mixed_differences": normalization.tolist()}

    def normalized(name, delta):
        probe, scale = signals[name]
        return differences(probe, theta + delta) / scale

    for name in signals:
        diagnostics[name]["root"] = closest_root(lambda delta: np.mean(normalized(name, delta)[:2]))
    proposal = diagnostics["refined"]["root"]
    if proposal is None:
        return 0., "no_refined_sign_change", diagnostics

    accepted = True
    for name in signals:
        before, after = normalized(name, 0.), normalized(name, proposal)
        diagnostics[name].update(before=before.tolist(), proposed=after.tolist())
        # Scores use the first two windows; the third independently checks the chosen root.
        accepted &= (np.max(np.abs(after[:2])) <= .5*np.max(np.abs(before[:2]))
                     and abs(after[2]) <= abs(before[2]))
    return (proposal, None, diagnostics) if accepted else (0., "unconfirmed_reduction", diagnostics)


def select_case(case, out):
    started = perf_counter()
    hx, hz = CASES[case]
    # Refit the previous late-loss comparator by propagating observables in time.
    # This has no access to any eigenvalue or mode of the full-chain Lindbladian.
    cache = out / "cache"
    build_observable_cache(case, cache, fields=(hx, hz))
    operators, vectors, imaginary = load_observables(case, cache, fields=(hx, hz))
    _, loss, _, baseline_diagnostics = setup_losses(operators, vectors, imaginary)
    starts = make_starts(np.arctan2(hx, hz), SEED + list(CASES).index(case), vary_phi=False)
    baseline = optimize(loss, starts, vary_phi=False, max_evaluations=120)
    delta, fallback, diagnostics = select_shift(hx, hz, baseline.angles)
    out.mkdir(parents=True, exist_ok=True)
    cache_info = json.loads((cache/f"{case}.json").read_text())
    write_json(out / f"{case}_selection.json", {
        "id": case, "n": N, "hx": hx, "hz_sites": hz, "J": J, "beta": BETA,
        "angles_rad": baseline.angles.tolist(), "baseline_loss": baseline.loss,
        "baseline_evaluations": baseline.evaluations, "baseline_diagnostics": baseline_diagnostics,
        "baseline_cache_checks": cache_info, "shared_delta_rad": delta,
        "proposal_fallback": fallback, "probe_times": PROBE_TIMES, "probe_settings": PROBE_SETTINGS,
        "probe_diagnostics": diagnostics, "seconds": perf_counter() - started,
    })
    print(f"{case} frozen selection δ={delta:.8g}, fallback={fallback}, seconds={perf_counter()-started:.2f}",
          flush=True)


def fit_tail(times, distance, estimated_bound):
    valid = ((times >= TAIL_WINDOW[0]) & (times <= TAIL_WINDOW[1])
             & (distance >= max(1e-9, 10 * estimated_bound)))
    if np.count_nonzero(valid) < 8 or np.ptp(times[valid]) < 4:
        return None
    x, y = times[valid], np.log(distance[valid])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope*x+intercept)
    quality = 1 - np.dot(residual, residual) / np.sum((y-y.mean())**2)
    return dict(rate=float(-slope), r_squared=float(quality), interval=[float(x[0]), float(x[-1])])


def audit_probe(exact, angles, candidates):
    """Compare the frozen TN decisions to the same time probe with exact dynamics."""
    from .local_curves import projection_curve
    from ..krylov_patch.backend import _pauli_energy
    from ..physics import product_density

    problem = exact.problem
    n, d = problem.n, exact.target.shape[0]
    observable = sum(_pauli_energy(((i, "z"),), n, problem.energy_vectors) for i in range(n)) / n
    diagonal = np.diag_indices(d)
    observable[diagonal] -= np.dot(observable[diagonal], problem.gibbs_eigenvalues)
    basis, coeffs, phase, diagnostics = projection_curve(problem, observable, np.asarray(PROBE_TIMES))
    if phase != 1.:
        raise ArithmeticError("The signed Z probe must be in the real sector")
    operators = (basis @ coeffs).T.reshape(len(PROBE_TIMES), d, d) / problem.scale

    def signal(rho):
        values = np.einsum("tij,ji->t", operators, exact.energy_state(rho)).real
        return -np.diff(values)

    normalization = signal(np.diag([1.] + [0.]*(d-1))) - signal(np.eye(d)/d)
    if np.any(np.abs(normalization) < 1e-6):
        return {"weak_exact_probe": True}

    def normalized(delta):
        return signal(product_density(shifted(angles, delta))) / normalization

    return {
        "evaluation_only_exact_time_probe_root": closest_root(lambda delta: np.mean(normalized(delta)[:2])),
        "signed_windows_at_frozen_candidates": {key: normalized(delta).tolist()
                                                for key, delta in candidates.items()},
        "exact_time_probe_error_bound_estimate": diagnostics["max_error_bound_estimate"],
    }


def score_case(case, out):
    from .late_exact_dynamics import build_exact_dynamics
    from ..physics import product_density

    if any(not (out / f"{key}_selection.json").is_file() for key in CASES):
        raise RuntimeError("Freeze every shift selection before the exact comparison")
    selection = json.loads((out / f"{case}_selection.json").read_text())
    angles = np.asarray(selection["angles_rad"])
    exact = build_exact_dynamics(selection["hx"], selection["hz_sites"], beta=BETA, J=J)
    modes = exact.slow_modes(count=4)
    candidates = {"late_loss": 0., "shared_shift": selection["shared_delta_rad"]}
    # The exact root is an evaluation-only control in the same offset interval.
    first_sector = min(modes, key=lambda key: modes[key].rates[0])
    sector = modes[first_sector]
    gap = float(sector.rates[0])
    count = sum(np.count_nonzero(abs(parts.rates - gap) < 1e-8) for parts in modes.values())
    if count == 1:
        def overlap(delta):
            rho = product_density(shifted(angles, delta))
            return float(sector.coefficients(exact.weighted_residual(rho))[0])

        root = closest_root(overlap)
        if root is not None:
            candidates["exact_root"] = root

    curves, records = {}, {}
    for key, delta in candidates.items():
        if key == "shared_shift" and delta == 0.:
            curves[key], records[key] = curves["late_loss"], records["late_loss"]
            continue
        rho = product_density(shifted(angles, delta))
        spectral = mode_record(exact, modes, rho)
        trace = exact.trajectory(rho, TIMES, THRESHOLDS)
        bound = trace["diagnostics"]["trace_distance_error_bound_estimate"]
        resolved = [item for item in spectral["modes"] if abs(item["coefficient"]) > 1e-9]
        records[key] = dict(delta_rad=delta, **spectral,
                            first_numerically_resolved_rate=resolved[0]["decay_rate"] if resolved else None,
                            tail_fit=fit_tail(TIMES, trace["distances"], bound),
                            hitting_times={f"{eps:g}": time for eps, time in trace["hitting_times"].items()},
                            trajectory_diagnostics=trace["diagnostics"])
        curves[key] = trace["distances"].tolist()
        print(f"{case} {key} δ={delta:.7g} overlap={spectral['slow_overlap']:.7g} "
              f"times={records[key]['hitting_times']}", flush=True)
    write_json(out / f"{case}.json", dict(id=case, label=case.replace("fresh_", "Chain "), n=N,
        hx=selection["hx"], hz_sites=selection["hz_sites"], beta=BETA, J=J, times=TIMES.tolist(),
        fallback=selection["proposal_fallback"], curves=curves, results=records,
        exact_dynamics_diagnostics=exact.diagnostics, exact_probe_audit=audit_probe(exact, angles, candidates)))


def render_cases(out):
    from .shared_shift_plot import render

    cases = [json.loads((out / f"{key}.json").read_text()) for key in CASES]
    render(out, cases)
    write_json(out / "summary.json", {
        "beta": BETA, "J": J, "seed": SEED, "shift_interval_rad": [-RADIUS, RADIUS],
        "probe_times": PROBE_TIMES, "probe_settings": PROBE_SETTINGS, "tail_window": TAIL_WINDOW,
        "phase_separation": "Observable-probe decisions frozen before evaluating exact spectrum.",
        "probe_definition": "Signed mean-Z differences between times separated by four, normalized by "
                            "the all-zero minus mixed difference. Solve the mean of the first two windows "
                            "at refined settings; require at least 50% improvement of the worst calibration "
                            "window and improvement on the held-out window at both resolutions.",
        "overlap_definition": "Projected Frobenius norm of the weighted initial residual on the first "
                              "nonzero eigenspace of the exact Hermitian KMS parent.",
        "cases": [{key: value for key, value in case.items() if key not in ("times", "curves")}
                  for case in cases],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stage", choices=("select", "score", "plot"), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "plot":
        render_cases(args.out)
    else:
        if args.case is None:
            parser.error("--case is required for selection and scoring")
        stage = select_case if args.stage == "select" else score_case
        stage(args.case, args.out)


if __name__ == "__main__":
    main()
