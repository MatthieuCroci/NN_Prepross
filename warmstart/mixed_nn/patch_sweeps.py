"""Bounded-patch size and temperature sweeps for the frozen mixed-size model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from main import ROOT, WarmStartPredictor
from .local_curves import initial_moments, write_json


OUT = ROOT / "results/mixed_nn_patch_sweeps_v2"
METHODS = ("nn", "zero", "mixed")
HX, HZ, J, BETA = .6, .2, 1., .75
SIZES = (2, 4, 6, 8, 10, 12, 16, 20)
BETAS = (.25, .35, .45, .55, .65, .75, .85, .95, 1.05, 1.15, 1.25, 1.4, 1.6, 1.8, 2., 2.25, 2.5)
SIZE_TIMES = np.arange(0., 52.25, .25)
PROBE_TIME = 4.
TARGET = 5e-3


def read_json(path):
    return json.loads(path.read_text())


def threshold_crossing(times, values):
    """Interpolate the first crossing with no subsequent sampled violation."""
    times, values = np.asarray(times), np.asarray(values)
    above = np.flatnonzero(values > TARGET)
    if not len(above):
        return float(times[0])
    i = above[-1]
    if i + 1 == len(times):
        return None
    frac = np.log(values[i] / TARGET) / np.log(values[i] / max(values[i+1], 1e-30))
    return float(times[i] + (times[i+1] - times[i]) * frac)


def predict(predictor, n):
    # At all bath temperatures use the prediction at the checkpoint's original beta.
    return predictor.predict(n=n, hx=HX, hz=HZ, beta=BETA, J=J, allow_extrapolation=True)


def metric_curves(evaluation, theta):
    moments = evaluation["moments"]
    specs = evaluation["specs"]
    count = 12*len(theta) - 9
    if len(specs) != count:
        raise ArithmeticError("The Pauli count differs from the tensor-network metric")
    angles = np.stack((theta, np.zeros(len(theta))))
    initial = initial_moments(angles, np.zeros_like(angles), specs)
    for i, key in enumerate(("nn", "zero")):
        np.testing.assert_allclose(moments[key][0], initial[i], atol=1e-8, rtol=0)
    np.testing.assert_allclose(moments["mixed"][0], 0., atol=1e-8, rtol=0)
    if any(np.max(np.abs(x)) > 1 + 1e-8 for x in moments.values()):
        raise ArithmeticError("The calculated Pauli expectation exceeds its physical range")
    own, thermal = evaluation["own_targets"], evaluation["thermal_targets"]

    def errors(target):
        return {key: np.sqrt(np.mean((moments[key]-target)**2, axis=1)).tolist() for key in METHODS}

    return {"centered": errors(own), "raw": errors(thermal),
            "stationary_boundary_mismatch": float(np.sqrt(np.mean((own-thermal)**2))),
            "diagnostics": evaluation["diagnostics"]}


def run_size(out):
    from .sweep_patch_backend import PatchSweep

    started = perf_counter()
    predictor = WarmStartPredictor()
    predictions = {n: predict(predictor, n) for n in SIZES}
    angles = {n: np.asarray(a["angles_rad"]) for n, a in predictions.items()}
    # Use one patch rule throughout the domain of the size fits.
    jobs = [(angles[n], buffer, 4) for n in SIZES for buffer in (3, 2)]
    results = PatchSweep(BETA, SIZE_TIMES).evaluate_many(jobs)
    cases = []
    for i, n in enumerate(SIZES):
        primary, secondary = [metric_curves(result, angles[n]) for result in results[2*i:2*i+2]]
        cases.append({"n": n, "angles_rad": angles[n].tolist(), "input_scope": predictions[n]["input_scope"],
                      "primary": primary, "narrower": secondary})
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "size_curves.json", {"time_grid": SIZE_TIMES.tolist(), "cases": cases,
               "checkpoint_sha256": hashlib.sha256(predictor.path.read_bytes()).hexdigest(),
               "seconds": perf_counter()-started})


def run_beta(beta, out):
    from .sweep_patch_backend import PatchSweep

    started = perf_counter()
    predictor = WarmStartPredictor()
    angles = np.asarray(predict(predictor, 20)["angles_rad"])
    results = PatchSweep(beta, np.array([0., PROBE_TIME])).evaluate_many([(angles, 3, 4), (angles, 2, 4)])
    primary, narrower = [metric_curves(result, angles) for result in results]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / f"beta_{beta:.2f}.json", {"beta": beta, "time": PROBE_TIME, "n": 20,
               "angles_rad": angles.tolist(), "primary": primary, "narrower": narrower,
               "checkpoint_sha256": hashlib.sha256(predictor.path.read_bytes()).hexdigest(),
               "seconds": perf_counter()-started})
    print(f"β={beta:.2f}: { {key: round(values[-1],6) for key,values in primary['raw'].items()} }",
          flush=True)


def references(cases, grid, checkpoint_sha):
    selected = {"sizes": [n for n in (20, 40) if n in SIZES],
                "horizons": [], "times": {key: [] for key in METHODS}}
    checks = {}
    beta_reference = {}
    for n in selected["sizes"]:
        original = read_json(ROOT / f"results/mixed_nn_n{n}_tn_v1/summary.json")
        expected = {"n": n, "hx": HX, "hz_sites": [HZ]*n, "beta": BETA, "J": J}
        if original["parameters"] != expected or original["integration"]["checkpoint_sha256"] != checkpoint_sha:
            raise ArithmeticError("Saved tensor-network runs use different Hamiltonians or checkpoints")
        case, = [c for c in cases if c["n"] == n]
        horizon = original["times"][-1]
        selected["horizons"].append(horizon)
        for key in METHODS:
            selected["times"][key].append(threshold_crossing(original["times"], original["curves"][key]))
        if n == 20:
            beta_reference = {"beta": BETA, "errors": {key: float(np.interp(PROBE_TIME, original["times"],
                                original["curves"][key])) for key in METHODS}}
        compare_at = np.array([4., 8., 16., horizon])
        checks[str(n)] = {"times": compare_at.tolist(),
                          "saved_tensor_network": {key: np.interp(compare_at, original["times"], values).tolist()
                                                   for key, values in original["curves"].items()},
                          **{f"patch_{metric}": {key: np.interp(compare_at, grid, values).tolist()
                              for key, values in case["primary"][metric].items()} for metric in ("raw", "centered")}}
    return selected, beta_reference, checks


def intervals(*series):
    return {key: {bound: [operation(values) if all(x is not None for x in values) else None
                         for values in zip(*(row[key] for row in series))]
                  for bound,operation in (("lower",min),("upper",max))} for key in METHODS}


LINEAR_FEATURES = {"linear": lambda n: n, "logarithmic": np.log,
                   "inverse-count saturation": lambda n: 1. / (12*n - 9)}
FIT_FORMULAS = {"linear": "a + b n", "logarithmic": "a + b ln(n)",
                "inverse-count saturation": "a + b/(12 n - 9)",
                "power law": "a n^b", "exponential saturation": "a [1 - exp(-n/b)]"}


def model_values(name, parameters, x):
    a, b = parameters
    if name in LINEAR_FEATURES:
        return a + b * LINEAR_FEATURES[name](x)
    if name == "power law":
        return a * x**b
    return -a * np.expm1(-x/b)


def fit_parameters(name, x, y):
    if name in LINEAR_FEATURES:
        columns = np.stack((np.ones_like(x), LINEAR_FEATURES[name](x)), axis=1)
        return np.linalg.lstsq(columns, y, rcond=None)[0]
    if name == "power law":
        initial, bounds = (float(np.min(y)), .3), ([0., 0.], [np.inf, 3.])
    else:
        initial, bounds = (float(np.max(y)), float(np.median(x))/2), ([0., .001], [np.inf, 1e4])
    solution = least_squares(lambda p: model_values(name, p, x) - y, initial, bounds=bounds)
    if not solution.success:
        raise ArithmeticError(f"{name} size fit failed")
    return solution.x


def size_fits(times):
    fits = {}
    x = np.asarray(SIZES, dtype=float)
    fine_x = np.linspace(x[0], x[-1], 241)
    for key, values in times.items():
        y = np.array(values, dtype=float)
        valid = np.isfinite(y)
        x_data, y_data = x[valid], y[valid]
        if len(x_data) < 4:
            continue
        candidates = {}
        for name, formula in FIT_FORMULAS.items():
            theta = fit_parameters(name, x_data, y_data)
            prediction = model_values(name, theta, fine_x)
            if np.min(prediction) < 0.:
                continue
            residuals = []
            for i in range(len(x_data)):
                keep = np.arange(len(x_data)) != i
                leave_one_out = fit_parameters(name, x_data[keep], y_data[keep])
                residuals.append(float(model_values(name, leave_one_out, x_data[i]) - y_data[i]))
            candidates[name] = {"formula": formula, "parameters": dict(a=float(theta[0]), b=float(theta[1])),
                                "rmse": float(np.sqrt(np.mean((model_values(name,theta,x_data)-y_data)**2))),
                                "leave_one_size_out_rmse": float(np.sqrt(np.mean(np.array(residuals)**2))),
                                "prediction": prediction.tolist()}
        name = min(candidates, key=lambda k: candidates[k]["leave_one_size_out_rmse"])
        prediction = candidates[name]["prediction"]
        for trial in candidates.values():
            del trial["prediction"]
        plot_name = {"exponential saturation": "saturating exp.",
                     "inverse-count saturation": "inverse count"}.get(name, name)
        fits[key] = {"x": fine_x.tolist(), "y": prediction, "label": plot_name,
                     "selected_model": name, "candidates": candidates, "sizes_used": x_data.tolist()}
    return fits


def render_summary(out):
    from .patch_sweep_plot import render

    size = read_json(out / "size_curves.json")
    cases, grid = size["cases"], size["time_grid"]
    primary, narrower = ({key: [threshold_crossing(grid, case[width]["centered"][key]) for case in cases]
                          for key in METHODS} for width in ("primary", "narrower"))
    # Preserve raw crossings alongside the stationary boundary mismatch. The
    # centered curve is a relaxation proxy with the patch's own target.
    raw = {key: [threshold_crossing(grid, case["primary"]["raw"][key]) for case in cases]
           for key in METHODS}
    tn, beta_tn, checks = references(cases, grid, size["checkpoint_sha256"])
    beta_records = [read_json(out / f"beta_{beta:.2f}.json") for beta in BETAS]
    if any(record["angles_rad"] != beta_records[0]["angles_rad"]
           or record["checkpoint_sha256"] != size["checkpoint_sha256"] for record in beta_records):
        raise ArithmeticError("The beta sweep changed the NN state or checkpoint")
    beta_main, beta_narrow = ({key: [row[width]["raw"][key][-1] for row in beta_records]
                               for key in METHODS} for width in ("primary", "narrower"))
    beta_centered, beta_centered_narrow = ({key: [row[width]["centered"][key][-1] for row in beta_records]
                                           for key in METHODS} for width in ("primary", "narrower"))
    summary = {
        "parameters": {"hx": HX, "hz": HZ, "J": J, "size_sweep_beta": BETA},
        "checkpoint_sha256": size["checkpoint_sha256"],
        "size_sweep": {"sizes": list(SIZES), "times": primary, "threshold": TARGET, "beta": BETA,
                       "metric": "same-patch Gibbs RMS", "fits": size_fits(primary),
                       "fit_selection": "Smallest leave-one-size-out RMSE among two-parameter fits.",
                       "horizons": [grid[-1]]*len(SIZES), "ranges": intervals(primary, narrower),
                       "tn_reference": tn, "raw_wider_target_times": raw,
                       "stationary_boundary_mismatch": [c["primary"]["stationary_boundary_mismatch"] for c in cases],
                       "plot_note": "All sizes use the same buffer rule and local Gibbs targets. "
                                    "The fits describe these patch results. Hollow markers show the saved n=20 full-chain run."},
        "beta_sweep": {"betas": BETAS, "errors": beta_main, "n": 20, "time": PROBE_TIME, "training_beta": BETA,
                       "ranges": intervals(beta_main, beta_narrow, beta_centered, beta_centered_narrow),
                       "range_label": "Patch / Gibbs-target sensitivity", "tn_reference": beta_tn,
                       "same_patch_gibbs_errors": beta_centered,
                       "plot_note": "The NN rotations are fixed to the β=0.75 prediction. Dynamics and wider "
                                    "thermal-patch Gibbs targets vary with β. Shading spans tested widths and Gibbs targets."},
        "reference_checks": checks,
    }
    write_json(out / "summary.json", summary)
    render(out, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("size", "beta", "plot"), required=True)
    parser.add_argument("--beta", type=float, choices=BETAS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "size":
        run_size(args.out)
    elif args.stage == "beta":
        if args.beta is None:
            parser.error("--beta is required for the beta stage")
        run_beta(args.beta, args.out)
    else:
        render_summary(args.out)


if __name__ == "__main__":
    main()
