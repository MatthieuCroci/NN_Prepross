"""Compare three starts under full-chain Gaussian KMS tensor-network dynamics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "QUIMB_NUM_THREAD_WORKERS"):
    os.environ[name] = "1"

import numpy as np

from main import ROOT, WarmStartPredictor

REPO = ROOT / "gibbs_state_prep"
sys.path.insert(0, str(REPO))

from gibbs_state_prep.algorithm.preparation_quimb import (
    I, X, Y, Z, IntegrationGrid, KMSGibbsSamplerQuimb, _operator_mps, _site_array,
    product_operator_mpo,
)
from warmstart.mixed_nn.tn_thermal import ising_terms, thermal_reference
from warmstart.mixed_nn.tn_relaxation_plot import render


DEFAULT_N, HX, HZ, J, BETA = 20, .6, .2, 1., .75
THRESHOLD = .01
METHODS = ("nn", "zero", "mixed")
AXES = "XYZ"
PAULIS = (I, X, Y, Z)
PAIR_BASIS = np.array([[np.kron(a, b) for b in PAULIS] for a in PAULIS])


def pauli_specs(n):
    singles = [((i, a),) for i in range(n) for a in AXES]
    pairs = [((i, a), (i + 1, b)) for i in range(n - 1) for a in AXES for b in AXES]
    return singles + pairs


def readout(state, order):
    """Contract the Pauli moments with shared trace environments on each site."""
    effects = np.array([a.T.ravel(order=order) for a in PAULIS])
    transfer = [np.einsum("abk,pk->pab", _site_array(state, i, False), effects)
                for i in range(state.L)]
    left = [np.ones(1, complex)]
    right = [None] * state.L + [np.ones(1, complex)]
    for tensor in transfer:
        left.append(left[-1] @ tensor[0])
    for i in reversed(range(state.L)):
        right[i] = transfer[i][0] @ right[i+1]
    trace = left[-1][0]
    if abs(trace) < 1e-14 or not np.isfinite(trace):
        raise FloatingPointError(f"Invalid trace {trace}")
    one = np.array([left[i] @ tensor[1:] @ right[i+1]
                    for i, tensor in enumerate(transfer)]) / trace
    pair = np.array([np.einsum("pa,qab,b->pq", left[i] @ transfer[i][1:],
                               transfer[i+1][1:], right[i+2])
                     for i in range(state.L-1)]) / trace
    moments = np.concatenate((one.ravel(), pair.ravel()))
    if not np.isfinite(moments).all() or np.max(np.abs(moments.imag)) > 1e-6:
        raise FloatingPointError("Invalid Pauli moments")
    coeffs = np.ones((state.L - 1, 4, 4))
    coeffs[:, 1:, 0] = one[:-1].real
    coeffs[:, 0, 1:] = one[1:].real
    coeffs[:, 1:, 1:] = pair.real
    reduced = np.einsum("npq,pqab->nab", coeffs, PAIR_BASIS) / 4
    minimum_eigenvalue = float(np.linalg.eigvalsh(reduced).min())
    return moments.real, trace, minimum_eigenvalue


def crossing(times, errors):
    """First crossing after which all remaining sampled values pass the target."""
    above = np.flatnonzero(errors > THRESHOLD)
    if not above.size:
        return float(times[0]), [float(times[0]), float(times[0])]
    last = above[-1]
    if last == len(times) - 1:
        return None, None
    t0, t1 = times[last:last+2]
    e0, e1 = errors[last:last+2]
    estimate = t0 + (t1-t0) * np.log(e0 / THRESHOLD) / np.log(e0 / max(e1, 1e-30))
    return float(estimate), [float(t0), float(t1)]


def thermal_targets(out, n, specs):
    path = out / "thermal_targets.npz"
    if not path.exists():
        targets = [thermal_reference(HX, [HZ]*n, specs, steps=steps, max_bond=80, cutoff=1e-17)
                   for steps in (96, 192)]
        with NamedTemporaryFile(dir=out, suffix=".npz", delete=False) as temp:
            np.savez_compressed(temp, coarse=targets[0], fine=targets[1])
        Path(temp.name).replace(path)
    with np.load(path) as data:
        fine, coarse = data["fine"], data["coarse"]
    if fine.shape != (len(specs),) or coarse.shape != fine.shape:
        raise ValueError(f"Gibbs reference in {path} does not match n={n}")
    return fine, float(np.max(np.abs(fine-coarse)))


def input_states(angles):
    vectors = np.column_stack((np.cos(angles / 2), np.sin(angles / 2)))
    return {"nn": [np.outer(v, v) for v in vectors],
            "zero": [np.diag([1., 0.])]*len(angles),
            "mixed": [I/2]*len(angles)}


def evolve_native(args, local_states, on_step):
    built = perf_counter()
    n = args.n
    sampler = KMSGibbsSamplerQuimb(
        ising_terms(HX, [HZ]*n, J), n_sites=n, beta=BETA,
        coupling_operators=[(i, op/np.sqrt(3)) for i in range(n) for op in (X,Y,Z)],
        q_filter="gaussian", sigma_jump=2/BETA, include_coherent_term=True,
        normalize_jumps=False, grid=IntegrationGrid(t_max=args.filter_time, dt=args.filter_dt),
        kappa_cutoff=args.kappa, tebd_step=args.filter_step, operator_max_bond=args.operator_bond,
        max_bond_dim=args.bond, cutoff=args.cutoff,
    )
    print(f"Built full-chain filtered MPOs in {perf_counter()-built:.2f}s", flush=True)
    states = {key: sampler.product_density_mpo(local_states[key]) for key in args.starts}
    for step in range(round(args.horizon/args.dt) + 1):
        record = {}
        for key, state in states.items():
            drift = 0.
            if step:
                states[key], drift = sampler._step(state, args.dt, "rk4")
            result, _, minimum = readout(_operator_mps(states[key]), "C")
            record[key] = (result, drift, minimum, int(states[key].max_bond() or 1))
        on_step(step, record)


def evolve_localized(args, local_states, on_step):
    from .tn_local_generator import LocalKMS

    built = perf_counter()
    sampler = LocalKMS(HX, [HZ]*args.n, J=J, beta=BETA, width=args.width, dt=args.dt,
                       max_bond=args.bond, cutoff=args.cutoff)
    print(f"Built width-{args.width} KMS gates in {perf_counter()-built:.2f}s", flush=True)
    # The gate convention is column-vectorization at each site.
    states = {key: _operator_mps(product_operator_mpo([rho.T for rho in local_states[key]]))
              for key in args.starts if key != "gibbs"}
    if "gibbs" in args.starts:
        from .tn_thermal import real_pauli_density_mps, thermal_density_mps
        thermal = thermal_density_mps(HX, [HZ]*args.n, beta=BETA, J=J,
                                      steps=192, max_bond=80, cutoff=1e-17)
        states["gibbs"] = real_pauli_density_mps(thermal, args.bond, args.cutoff)
    for step in range(round(args.horizon/args.dt) + 1):
        record = {}
        for key, state in states.items():
            if step:
                states[key] = sampler.step(state)
            result, trace, minimum = readout(states[key], "F")
            record[key] = (result, float(abs(trace-1)), minimum, int(states[key].max_bond() or 1))
        on_step(step, record)


def simulate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    if not np.isclose(args.horizon / args.dt, round(args.horizon / args.dt)):
        raise ValueError("horizon must be a multiple of dt")
    predictor = WarmStartPredictor()
    prediction = predictor.predict(hx=HX, hz=HZ, n=args.n, beta=BETA, J=J,
                                   allow_extrapolation=args.allow_extrapolation)
    angles = np.asarray(prediction["angles_rad"])
    if angles.shape != (args.n,) or not np.isfinite(angles).all():
        raise ValueError(f"NN must return one finite angle for each of the {args.n} sites")
    with NamedTemporaryFile(mode="w", dir=args.out, suffix=".json", delete=False) as temp:
        json.dump(prediction, temp, indent=2)
        temp.write("\n")
    Path(temp.name).replace(args.out/"nn_prediction.json")
    specs = pauli_specs(args.n)
    targets, thermal_diff = thermal_targets(args.out, args.n, specs)
    settings = vars(args).copy()
    settings["out"] = str(settings["out"])
    settings.update(repo_commit=subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
                    checkpoint_sha256=hashlib.sha256(predictor.path.read_bytes()).hexdigest(),
                    thermal_refinement_max_delta=thermal_diff, parameters=prediction["input"],
                    threshold=THRESHOLD, pauli_supports=specs, input_scope=prediction["input_scope"],
                    training_sizes=prediction["training_sizes"])
    (args.out/f"{args.tag}.json").write_text(json.dumps(settings, indent=2) + "\n")
    path = args.out/f"{args.tag}.npz"
    records = {key: [] for key in args.starts}
    diagnostics = {key: [] for key in args.starts}
    started = perf_counter()

    def on_step(step, values):
        for key, (moments, drift, minimum, max_bond) in values.items():
            records[key].append(moments)
            diagnostics[key].append((drift, minimum, max_bond))
        if step == 0 or step % args.record_every == 0 or step == round(args.horizon/args.dt):
            data = {key: np.array(value) for key, value in records.items()}
            data.update({key+"_diagnostics": diagnostic for key, diagnostic in diagnostics.items()})
            data.update(times=args.dt*np.arange(step+1), targets=targets)
            temp = path.with_suffix(".pending.npz")
            np.savez_compressed(temp, **data)
            temp.replace(path)
            rms = {key: round(float(np.linalg.norm(value[-1]-targets)/np.sqrt(len(targets))), 6)
                   for key, value in data.items() if key in args.starts}
            print(f"t={step*args.dt:.3f} seconds={perf_counter()-started:.1f} {rms}", flush=True)

    local_states = input_states(angles)
    evolve = evolve_localized if args.engine == "localized" else evolve_native
    evolve(args, local_states, on_step)


def plot_results(out, tag, comparisons):
    with np.load(out/f"{tag}.npz") as data:
        times = data["times"]
        targets = data["targets"]
        moments = {key: data[key] for key in METHODS}
        diagnostics = {key: data[key+"_diagnostics"] for key in METHODS}
    curves = {key: np.sqrt(np.mean((value-targets)**2, axis=1)) for key, value in moments.items()}
    checks, bands = {}, {key: {"lower": curve.copy(), "upper": curve.copy()}
                        for key, curve in curves.items()}
    for name in comparisons:
        with np.load(out/f"{name}.npz") as data:
            end = min(times[-1], data["times"][-1])
            included = times <= end + 1e-10
            checks[name] = {}
            if "gibbs" in data:
                deviation = data["gibbs"] - data["gibbs"][0]
                checks[name]["gibbs_drift"] = {
                    "horizon": float(data["times"][-1]),
                    "max_rms": float(np.sqrt(np.mean(deviation**2, axis=1)).max()),
                    "max_single_observable_delta": float(np.abs(deviation).max()),
                }
            for key in METHODS:
                if key not in data:
                    continue
                errors = np.sqrt(np.mean((data[key]-targets)**2, axis=1))
                aligned = np.interp(times[included], data["times"], errors)
                exact_grid = np.minimum(np.searchsorted(data["times"], times[included]),
                                        len(data["times"]) - 1)
                same_times = np.allclose(data["times"][exact_grid], times[included])
                bands[key]["lower"][included] = np.minimum(bands[key]["lower"][included], aligned)
                bands[key]["upper"][included] = np.maximum(bands[key]["upper"][included], aligned)
                checks[name][key] = {"max_rms_curve_delta": float(np.max(np.abs(curves[key][included]-aligned))),
                                     "hitting_time": crossing(data["times"], errors)[0]}
                if same_times:
                    delta = moments[key][included] - data[key][exact_grid]
                    checks[name][key]["max_moment_rms_delta"] = float(np.sqrt(np.mean(delta**2, axis=1)).max())
    times_and_brackets = {key: crossing(times, value) for key, value in curves.items()}
    settings = json.loads((out/f"{tag}.json").read_text())
    plot_note = f"RMS over {len(targets)} Pauli moments against an independent Gibbs reference. "
    if settings["engine"] == "localized":
        plot_note += f"The full-chain evolution uses KMS gates on up to {settings['width']} spins."
    summary = dict(parameters=settings["parameters"], times=times.tolist(), threshold=THRESHOLD,
                   curves={key: value.tolist() for key, value in curves.items()},
                   hitting_times={key: value[0] for key, value in times_and_brackets.items()},
                   hitting_brackets={key: value[1] for key, value in times_and_brackets.items()},
                   horizon=float(times[-1]), integration=settings, sensitivity=checks,
                   min_two_site_eigenvalue={key: float(value[:, 1].min()) for key, value in diagnostics.items()},
                   max_raw_trace_error={key: float(value[:, 0].max()) for key, value in diagnostics.items()},
                   threshold_label="Time to reach and stay below 0.01 on the sampled grid",
                   plot_note=plot_note)
    if comparisons:
        summary["reference_bands"] = {key: {side: x.tolist() for side, x in sides.items()}
                                      for key, sides in bands.items()}
        summary["plot_note"] += " Shading shows numerical sensitivity."
    (out/"summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(out, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--allow-extrapolation", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tag", default="tebd_w5")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--compare", nargs="*", default=[])
    parser.add_argument("--starts", nargs="+", choices=(*METHODS, "gibbs"), default=list(METHODS))
    parser.add_argument("--engine", choices=("native", "localized"), default="localized")
    parser.add_argument("--width", type=int, choices=(3, 4, 5), default=5)
    parser.add_argument("--horizon", type=float, default=24.)
    parser.add_argument("--dt", type=float, default=.25)
    parser.add_argument("--bond", type=int, default=20)
    parser.add_argument("--operator-bond", type=int, default=6)
    parser.add_argument("--filter-time", type=float, default=2.5)
    parser.add_argument("--filter-dt", type=float, default=.1)
    parser.add_argument("--filter-step", type=float, default=.1)
    parser.add_argument("--kappa", type=float, default=24.)
    parser.add_argument("--cutoff", type=float, default=1e-9)
    parser.add_argument("--record-every", type=int, default=2)
    args = parser.parse_args()
    if args.n < 2:
        parser.error("n must be at least 2")
    if args.out is None:
        args.out = ROOT / f"results/mixed_nn_n{args.n}_tn_v1"
    if args.engine == "native" and "gibbs" in args.starts:
        parser.error("The Gibbs-start diagnostic is available with the localized engine")
    if args.plot:
        plot_results(args.out, args.tag, args.compare)
    else:
        simulate(args)


if __name__ == "__main__":
    main()
