"""Whole-chain local-observable validation of the frozen product-state model.

Run from the project directory with
    python3 -m warmstart.mixed_nn.full_chain_validation_pilot

Every observable and thermal reference uses the complete chain. The size
experiment covers n=2,4,6,8 at beta=.75. The temperature experiment covers
n=8 only, using the angles predicted at beta=.75 throughout.
"""

from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path
from textwrap import fill
from time import perf_counter
import warnings

import numpy as np
from scipy.integrate import solve_ivp

from main import ROOT, WarmStartPredictor
from ..krylov_patch.backend import _pauli_energy
from ..physics import product_density
from .late_exact_dynamics import build_exact_dynamics
from .sweep_patch_backend import PatchSweep


SIZES = (2, 4, 6, 8)
BETAS = (.25, .5, .75, 1., 1.5, 2.)
METHODS = ("nn", "zero", "mixed")
HX, HZ, J, TRAINING_BETA = .6, .2, 1., .75
TARGET = .005
TIMES = np.arange(0., 40.125, .25)
DEFAULT_OUT = ROOT / "results/full_chain_validation_pilot_v1"
EXPECTED_CHECKPOINT_SHA = "b0a43efbd705d06a3a7c545057c6746504bb082283da11e8689b25c5f16657e5"


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _rms(result):
    target = result["thermal_targets"]
    np.testing.assert_allclose(target, result["own_targets"], atol=1e-12, rtol=0)
    diagnostics = result["diagnostics"]
    if (diagnostics["dynamic_full_chain_fraction"] != 1.
            or diagnostics["thermal_full_chain_fraction"] != 1.):
        raise ArithmeticError("A whole-chain validation job used truncated spatial support")
    return {key: np.sqrt(np.mean((values-target)**2, axis=1))
            for key, values in result["moments"].items()}


def _crossing(times, errors):
    above = np.flatnonzero(errors > TARGET)
    if not len(above):
        return {"time": float(times[0]), "bracket": [float(times[0])]*2}
    last = int(above[-1])
    if last+1 == len(times):
        return {"time": None, "bracket": None}
    left, right = times[last:last+2]
    fraction = np.log(errors[last]/TARGET) / np.log(errors[last]/max(errors[last+1], 1e-30))
    return {"time": float(left+(right-left)*fraction), "bracket": [float(left), float(right)]}


def _audit(n4_result, theta):
    """Replay all n4 states by direct complex GKLS density integration."""
    dynamics = build_exact_dynamics(HX, [HZ]*4, beta=TRAINING_BETA, J=J)
    problem = dynamics.problem
    vectors = problem.energy_vectors
    jumps = problem.jumps
    adjoints = jumps.conj().swapaxes(-1,-2)
    rate = np.sum(adjoints@jumps, axis=0)
    coherent = problem.coherent
    probes = np.asarray([_pauli_energy(spec, 4, vectors) for spec in n4_result["specs"]])
    states = {
        "nn": product_density(np.column_stack((theta, np.zeros(4)))),
        "zero": np.diag([1.]+[0.]*15),
        "mixed": np.eye(16)/16,
    }
    audit_times = np.asarray([0., 4., 16., 32., 40.])
    indices = np.rint(audit_times/.25).astype(int)

    def derivative(_, flat):
        rho = flat.reshape(16,16)
        out = -1j*(coherent@rho-rho@coherent)
        out += np.sum(jumps@rho@adjoints, axis=0)-(rate@rho+rho@rate)/2
        return out.reshape(-1)

    rows = {}
    for key, state in states.items():
        state = vectors.T@state@vectors
        solved = solve_ivp(derivative, (0.,audit_times[-1]), state.astype(complex).ravel(),
                           t_eval=audit_times, method="DOP853", rtol=2e-12, atol=2e-14)
        if not solved.success:
            raise ArithmeticError(solved.message)
        rho = solved.y.T.reshape(-1,16,16)
        measured = np.einsum("kij,tji->tk", probes, rho)
        error = float(np.max(np.abs(measured-n4_result["moments"][key][indices])))
        minimum = float(np.linalg.eigvalsh(rho).min())
        trace = float(np.max(np.abs(np.trace(rho, axis1=1, axis2=2)-1)))
        if max(error, -minimum, trace) > 1e-8:
            raise ArithmeticError(f"Independent whole-chain replay failed for {key}")
        rows[key] = dict(maximum_observable_disagreement=error,
                         maximum_trace_error=trace, minimum_density_eigenvalue=minimum,
                         rhs_evaluations=solved.nfev)
    return dict(n=4, method="Direct complex GKLS DOP853 density integration",
                times=audit_times.tolist(), generator_checks=dynamics.diagnostics, states=rows)


def _render(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"nn": ("Frozen NN", "#1765A8", "o"),
              "zero": ("All zero", "#AC501D", "s"),
              "mixed": ("Maximally mixed", "#167B65", "D")}
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    size = summary["size_sweep"]
    beta = summary["beta_sweep"]
    for stem, data, title, xlabel, ylabel, note in (
        ("full_chain_convergence_vs_n", size, "Whole-chain validation through eight qubits",
         "Number of qubits", r"Time to local Pauli RMS $\leq 0.005$",
         "Every observable evolves on the complete chain. Crossings stay below the threshold "
         "at every later sample through t=40. Lines connect measured sizes."),
        ("full_chain_n8_error_vs_beta", beta, "Temperature transfer on the complete eight-qubit chain",
         r"Inverse temperature $\beta$", r"Local Pauli RMS at $t=4$",
         "The n=8 preparation uses the frozen beta=0.75 prediction at every temperature. "
         "The generator and complete Gibbs target are recomputed for each beta."),
    ):
        fig, ax = plt.subplots(figsize=(8.8,5.8))
        fig.suptitle(title, fontsize=16, y=.97)
        subtitle = r"$H=-\sum ZZ-0.6\sum X-0.2\sum Z$  ·  Gaussian KMS sampler"
        if stem.endswith("vs_n"):
            subtitle += r"  ·  $\beta=0.75$"
        fig.text(.5,.903, subtitle, ha="center")
        x = data["sizes"] if stem.endswith("vs_n") else data["betas"]
        for key, (label,color,marker) in styles.items():
            ax.plot(x, data["times"][key] if stem.endswith("vs_n") else data["errors"][key],
                    color=color, marker=marker, label=label, linewidth=2)
        if stem.endswith("vs_n"):
            ax.set_xticks(SIZES)
        else:
            ax.axvline(TRAINING_BETA, color="#74818E", ls=":", lw=1.2, label="Training beta")
            ax.set_yscale("log")
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend(frameon=True, fontsize=10)
        fig.text(.11,.035,fill(note,width=105), fontsize=9, va="bottom")
        fig.subplots_adjust(left=.11,right=.97,top=.84,bottom=.21)
        for suffix in ("png","pdf"):
            fig.savefig(out/f"{stem}.{suffix}",dpi=200)
        plt.close(fig)


def run(out):
    started = perf_counter()
    predictor = WarmStartPredictor()
    checkpoint_sha = hashlib.sha256(predictor.path.read_bytes()).hexdigest()
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA:
        raise ArithmeticError("The frozen experiment checkpoint changed")
    predictions = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        for n in SIZES:
            predictions[n] = predictor.predict(hx=HX,hz=HZ,n=n,allow_extrapolation=n<6)
    angles = {n:np.asarray(row["angles_rad"]) for n,row in predictions.items()}
    out.mkdir(parents=True,exist_ok=True)
    _write(out/"protocol.json", dict(
        parameters=dict(hx=HX,hz=HZ,J=J,training_beta=TRAINING_BETA),
        sizes=SIZES, betas=BETAS, beta_sweep_n=8, threshold=TARGET,
        times=TIMES.tolist(), beta_probe_time=4., methods=METHODS,
        metric="RMS over all 3n single-site and 9(n-1) adjacent-pair Pauli expectations",
        target="Complete numerical Gibbs state of the same Hamiltonian and temperature",
        dynamics_buffer=None,thermal_buffer=None,
        checkpoint_sha256=checkpoint_sha,
        preparation="One Ry angle per site from the frozen mixed-size checkpoint",
        output_scope="n=2 and n=4 size extrapolation; n=6 and n=8 were training sizes",
        numerical_scope="Finite-precision Krylov error estimates; no generator support truncation",
        command="python3 -m warmstart.mixed_nn.full_chain_validation_pilot",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    ))
    size_solver = PatchSweep(TRAINING_BETA,TIMES)
    phase_started = perf_counter()
    size_results = size_solver.evaluate_many([(angles[n],None,None) for n in SIZES])
    size_seconds = perf_counter()-phase_started
    print(f"Whole-chain size curves completed in {size_seconds:.2f}s",flush=True)
    size_errors = [_rms(result) for result in size_results]
    size_crossings = [{key:_crossing(TIMES,errors[key]) for key in METHODS} for errors in size_errors]
    if any(row[key]["time"] is None for row in size_crossings for key in METHODS):
        raise ArithmeticError("The size pilot horizon does not cover all three threshold crossings")
    _write(out/"size_curves.json",dict(
        times=TIMES.tolist(),cases=[dict(n=n,angles_rad=angles[n].tolist(),
              input_scope=predictions[n]["input_scope"],
              rms={key:curve.tolist() for key,curve in errors.items()},
              target=result["thermal_targets"].tolist(),
              crossings=crossings,diagnostics=result["diagnostics"])
             for n,errors,result,crossings in zip(SIZES,size_errors,size_results,size_crossings)],
        cache_diagnostics=size_solver.diagnostics,seconds=size_seconds))
    beta_results = []
    for beta in BETAS:
        phase_started = perf_counter()
        solver = PatchSweep(beta,np.array([0.,4.]),dynamics_method="direct")
        result = solver.evaluate(angles[8],dynamics_buffer=None,thermal_buffer=None)
        errors = _rms(result)
        row = dict(beta=beta,errors={key:float(errors[key][-1]) for key in METHODS},
                   diagnostics=result["diagnostics"],seconds=perf_counter()-phase_started)
        beta_results.append(row)
        print(f"n=8 beta={beta:g} completed in {row['seconds']:.2f}s",flush=True)
    anchor = next(row for row in beta_results if row["beta"]==TRAINING_BETA)
    t4 = int(np.flatnonzero(TIMES==4.)[0])
    anchor_error = max(abs(anchor["errors"][key]-size_errors[-1][key][t4]) for key in METHODS)
    if anchor_error>1e-8:
        raise ArithmeticError("Independent adjoint and KMS projections disagree at the temperature anchor")
    _write(out/"beta_curves.json",dict(n=8,time=4.,training_beta=TRAINING_BETA,
                                     angles_rad=angles[8].tolist(),cases=beta_results,
                                     maximum_anchor_solver_disagreement=anchor_error))
    audit_started = perf_counter()
    audit = _audit(size_results[1],angles[4])
    audit["seconds"] = perf_counter()-audit_started
    audit["independent_temperature_anchor_solver_disagreement"] = anchor_error
    _write(out/"audit.json",audit)
    summary = dict(
        parameters=dict(hx=HX,hz=HZ,J=J),
        size_sweep=dict(sizes=SIZES,beta=TRAINING_BETA,threshold=TARGET,
                        times={key:[r[key]["time"] for r in size_crossings] for key in METHODS},
                        brackets={key:[r[key]["bracket"] for r in size_crossings] for key in METHODS},
                        validation_horizon=float(TIMES[-1]),grid_step=.25,
                        complete_chain=True),
        beta_sweep=dict(n=8,time=4.,betas=BETAS,
                        errors={key:[r["errors"][key] for r in beta_results] for key in METHODS},
                        angles_held_at_training_beta=TRAINING_BETA,complete_chain=True),
        timing=dict(size_seconds=size_seconds,beta_seconds=sum(r["seconds"] for r in beta_results),
                    independent_audit_seconds=audit["seconds"],total_seconds=perf_counter()-started),
        checkpoint_sha256=checkpoint_sha,
        interpretation="Full-chain local-observable numerical pilot; local RMS is the tested accuracy criterion",
    )
    _write(out/"summary.json",summary)
    _render(out,summary)
    print(json.dumps(summary["timing"]),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--plot-only",action="store_true")
    args=parser.parse_args()
    if args.plot_only:
        _render(args.out,json.loads((args.out/"summary.json").read_text()))
    else:
        if (args.out/"summary.json").exists():
            raise FileExistsError("Choose a new output directory to preserve the completed pilot")
        run(args.out)


if __name__=="__main__":
    main()
