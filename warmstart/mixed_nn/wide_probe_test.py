"""Compare spectrum-free five- and seven-spin shift selectors on fresh n=8 chains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .late_angle_test import (BETA, J, ROOT, TIMES, build_observable_cache, load_observables,
                              mode_record, setup_losses, write_json)
from .late_exact_optimize import make_starts, optimize
from .shared_shift_test import PROBE_TIMES, THRESHOLDS, audit_probe, closest_root, differences, fit_tail, shifted


OUT = ROOT / "results/shared_shift_n8_width_v1"
SEED = 2026111708
SIZES = (5, 7)
SETTINGS = dict(dt=.125, bond=32, cutoff=1e-16)


def fresh_cases():
    rng = np.random.default_rng(SEED)
    return {f"fresh_{i+1}": (hx, tuple(np.round(rng.uniform(.1, .3, 8), 6)))
            for i, hx in enumerate((.35, .52, .74, .92))}


CASES = fresh_cases()


def read_json(path):
    return json.loads(path.read_text())


def fit_anchor(case, out):
    """Reproduce the small-chain late-loss baseline using time propagation."""
    hx, hz = CASES[case]
    started = perf_counter()
    with TemporaryDirectory(prefix=f"wide-probe-{case}-") as cache_name:
        cache = Path(cache_name)
        build_observable_cache(case, cache, fields=(hx, hz))
        operators, vectors, imaginary = load_observables(case, cache, fields=(hx, hz))
        _, loss, _, diagnostics = setup_losses(operators, vectors, imaginary)
        checks = read_json(cache / f"{case}.json")
    starts = make_starts(np.arctan2(hx, hz), SEED + list(CASES).index(case), vary_phi=False)
    fit = optimize(loss, starts, vary_phi=False, max_evaluations=120)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"{case}_anchor.json", {
        "id": case, "n": len(hz), "hx": hx, "hz_sites": hz, "beta": BETA, "J": J,
        "angles_rad": fit.angles.tolist(), "late_loss": fit.loss, "evaluations": fit.evaluations,
        "cache_checks": checks, "loss_diagnostics": diagnostics, "seconds": perf_counter() - started,
    })
    print(f"{case} frozen late-loss anchor, loss={fit.loss:.7g}", flush=True)


def select(case, out):
    from .shared_shift_probe import MagnetizationProbe

    anchor = read_json(out / f"{case}_anchor.json")
    theta = np.asarray(anchor["angles_rad"])[:, 0]
    reports = {}
    evaluators = {}
    for width in SIZES:
        name = f"width_{width}"
        probe = MagnetizationProbe(anchor["hx"], anchor["hz_sites"], width=width, times=PROBE_TIMES, **SETTINGS)
        scale = differences(probe, np.zeros_like(theta)) + np.diff(probe.mixed_values())
        settings = {"numerics": probe.diagnostics, "zero_minus_mixed_differences": scale.tolist()}
        if np.min(np.abs(scale)) < 1e-6:
            reports[name] = dict(settings, proposed_delta_rad=None, applied_delta_rad=0., fallback="weak_probe")
            continue

        def windows(delta, probe=probe, scale=scale):
            return differences(probe, theta + delta) / scale

        evaluators[name] = windows
        root = closest_root(lambda d: np.mean(windows(d)[:2]))
        before = windows(0.)
        after = windows(root) if root is not None else None
        if after is None:
            fallback = "no_sign_change"
        elif np.max(np.abs(after[:2])) > .5*np.max(np.abs(before[:2])) or abs(after[2]) > abs(before[2]):
            fallback = "unconfirmed_by_late_window"
        else:
            fallback = None
        reports[name] = dict(settings, proposed_delta_rad=root, applied_delta_rad=root if fallback is None else 0.,
                             fallback=fallback, windows_at_zero=before.tolist(),
                             windows_at_proposal=None if after is None else after.tolist())
        print(f"{case} {name}: proposed={root}, fallback={fallback}", flush=True)

    for label, window in evaluators.items():
        reports[label]["windows_at_proposals"] = {name: window(report["proposed_delta_rad"]).tolist()
                                                   for name, report in reports.items()
                                                   if report["proposed_delta_rad"] is not None}
    narrow, wide = (reports[f"width_{width}"]["applied_delta_rad"] for width in SIZES)
    # Check the proposed policy for later labels. Do not use it to hide an individual probe failure.
    agreement = narrow * wide > 0 and abs(narrow-wide) <= max(.0002, .25*abs(wide))
    write_json(out / f"{case}_selection.json", {"id": case, "probe_times": PROBE_TIMES,
        "probe_settings": SETTINGS, "supports": reports, "cross_support_agreement": agreement})


def score(case, out):
    from .late_exact_dynamics import build_exact_dynamics
    from ..physics import product_density

    if any(not (out / f"{key}_selection.json").is_file() for key in CASES):
        raise RuntimeError("Freeze all support-probe selections before exact scoring")
    anchor = read_json(out / f"{case}_anchor.json")
    selection = read_json(out / f"{case}_selection.json")
    initial = np.asarray(anchor["angles_rad"])
    dynamics = build_exact_dynamics(anchor["hx"], anchor["hz_sites"], beta=BETA, J=J)
    modes = dynamics.slow_modes(count=4)
    candidates = {"late_loss": 0., **{key: record["applied_delta_rad"]
                                      for key, record in selection["supports"].items()}}
    records, curves = {}, {}
    for name, delta in candidates.items():
        if name != "late_loss" and delta == 0.:
            records[name] = records["late_loss"].copy()
            curves[name] = curves["late_loss"]
            continue
        rho = product_density(shifted(initial, delta))
        data = dynamics.trajectory(rho, TIMES, THRESHOLDS)
        diagnostic = data["diagnostics"]
        records[name] = {"delta_rad": delta, **mode_record(dynamics, modes, rho),
                         "hitting_times": {f"{eps:g}": t for eps, t in data["hitting_times"].items()},
                         "tail_fit": fit_tail(TIMES, data["distances"],
                                              diagnostic["trace_distance_error_bound_estimate"]),
                         "trajectory_checks": diagnostic}
        curves[name] = data["distances"].tolist()
        print(f"{case} {name}: overlap={records[name]['slow_overlap']:.7g}, "
              f"times={records[name]['hitting_times']}", flush=True)

    first = min(modes.values(), key=lambda sector: sector.rates[0])
    gap = float(first.rates[0])
    count = sum(np.count_nonzero(np.abs(sector.rates - gap) < 1e-8) for sector in modes.values())
    exact_mode_root = None
    if count == 1:
        def signed_overlap(delta):
            return float(first.coefficients(dynamics.weighted_residual(
                product_density(shifted(initial, delta))))[0])

        exact_mode_root = closest_root(signed_overlap)
    write_json(out / f"{case}.json", {
        "id": case, "hx": anchor["hx"], "hz_sites": anchor["hz_sites"], "n": anchor["n"],
        "beta": BETA, "J": J, "times": TIMES.tolist(), "curves": curves, "results": records,
        "selection": selection, "exact_mode_root_rad_evaluation_only": exact_mode_root,
        "exact_probe_audit": audit_probe(dynamics, initial, candidates),
        "exact_dynamics_checks": dynamics.diagnostics,
    })


def summarize(out):
    cases = [read_json(out / f"{key}.json") for key in CASES]
    write_json(out / "summary.json", {
        "probe_times": PROBE_TIMES, "gate_supports": SIZES, "probe_settings": SETTINGS,
        "case_seed": SEED,
        "protocol": "Select each shared shift using the first two signed normalized Z-drift windows. "
                    "Keep the original angles when the third window or maximum fit residual fails. "
                    "All proposals frozen before exact full-chain scoring.",
        "label_agreement_rule": "Both widths accept, same sign, and difference within max(0.0002 rad, "
                                 "25% of the width-7 shift). Diagnostic only.",
        "numerical_controls": [read_json(path) for path in sorted(out.glob("*_time_step_control.json"))],
        "cases": [{k: v for k, v in case.items() if k not in ("times", "curves")} for case in cases],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    stages = {"anchor": fit_anchor, "select": select, "score": score}
    parser.add_argument("--stage", choices=(*stages, "summarize"), required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "summarize":
        summarize(args.out)
        return
    if args.case is None:
        parser.error("--case is required for anchor, select and score")
    stages[args.stage](args.case, args.out)


if __name__ == "__main__":
    main()
