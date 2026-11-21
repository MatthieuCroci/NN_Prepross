"""Extend the existing n4 preparations to D=1e-3 and draw explicit times.

    python3 -m warmstart.mixed_nn.n4_threshold_comparison

Reuses all 67 initial states, fields and frozen NN weights from the n4 test.
Only the evaluation horizon, reporting threshold and figure layout change.
"""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from ..patch_study.backend import build_problem
from .n4_convergence import energy_curve, distance_curve
from .threshold_plot import render

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/"results/mixed_nn_n4_convergence_v1"
OUT = ROOT/"results/mixed_nn_n4_threshold_v1"
EPSILON = 1e-3


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def main():
    if OUT.exists():
        raise FileExistsError(f"Protecting existing experiment: {OUT}")
    started = time.perf_counter()
    source_hash = sha(SOURCE/"curves.npz")
    source_protocol = json.loads((SOURCE/"protocol.json").read_text())
    previous_plot = json.loads((SOURCE/"plot_provenance.json").read_text())
    assert previous_plot["curve_sha256"] == source_hash
    checkpoint = ROOT/"runs/mixed_nn_v1/selected.pt"
    assert sha(checkpoint) == source_protocol["checkpoint_sha256"]
    with np.load(SOURCE/"curves.npz") as data:
        saved = {name:data[name].copy() for name in data.files}
    p = source_protocol["parameters"]
    OUT.mkdir()
    protocol = {"n":4,"parameters":p,"epsilon":EPSILON,"random_count":64,
        "source_experiment":str(SOURCE),"source_curves_sha256":source_hash,
        "checkpoint_sha256":source_protocol["checkpoint_sha256"],"source_sha256":sha(__file__),
        "state_order":source_protocol["state_order"],"random_seed":source_protocol["random_seed"],
        "random_distribution":source_protocol["random_distribution"],
        "preparations":"Exactly the original NN, zero, mixed and 64 random product states",
        "horizon_rule":"All individual threshold crossings plus 12 percent margin, rounded up to a multiple of five",
        "retraining":False,"patch_approximation":False,"size_extrapolation":True,
        "metric":"Full-system trace distance to the exact numerical Gibbs state",
        "rate_normalization":source_protocol["rate_normalization"]}
    write(OUT/"protocol.json",protocol)
    problem = build_problem(**p)
    sigma = np.diag(problem.gibbs_eigenvalues)
    coefficients = np.asarray([problem.coefficients(rho) for rho in saved["initial_states"]])
    hitting = []
    for c in coefficients:
        def residual(t):
            return float(distance_curve(energy_curve(problem,c,[t]),sigma)[0]-EPSILON)
        upper = 20.
        while residual(upper)>0 and upper<160:
            upper *= 2
        hitting.append(float(brentq(residual,0.,upper,xtol=1e-11,rtol=1e-11)))
    hitting = np.asarray(hitting)
    horizon = float(5*np.ceil(1.12*hitting.max()/5))
    times = np.linspace(0.,horizon,int(horizon*20)+1)
    previous_time_mask = times<=saved["times"][-1]
    np.testing.assert_allclose(times[previous_time_mask],saved["times"],rtol=0,atol=1e-14)
    curves, checks = [], []
    for index,c in enumerate(coefficients):
        matrices = energy_curve(problem,c,times)
        values = distance_curve(matrices,sigma)
        hermitian = (matrices+matrices.conj().swapaxes(-1,-2))/2
        # Independent matrix-exponential propagation at every measured crossing.
        initial = problem.energy_vectors.conj().T@saved["initial_states"][index]@problem.energy_vectors
        at_hit = (expm(hitting[index]*problem.liouvillian)@initial.reshape(-1)).reshape(16,16)
        spectral_hit = energy_curve(problem,c,[hitting[index]])[0]
        row = {"state_index":index,
            "previous_curve_max_error":float(np.max(np.abs(values[previous_time_mask]-saved["trace_distances"][index]))),
            "matrix_exponential_max_entry_error":float(np.max(np.abs(at_hit-spectral_hit))),
            "independent_threshold_residual":abs(float(distance_curve(at_hit[None],sigma)[0])-EPSILON),
            "trace_error":float(np.max(np.abs(np.trace(matrices,axis1=1,axis2=2)-1))),
            "hermiticity_error":float(np.max(np.abs(matrices-matrices.conj().swapaxes(-1,-2)))),
            "minimum_eigenvalue":float(np.linalg.eigvalsh(hermitian).min()),
            "maximum_distance_increase":float(max(0.,np.diff(values).max()))}
        if max(row["previous_curve_max_error"],row["matrix_exponential_max_entry_error"],
               row["independent_threshold_residual"],row["trace_error"],row["hermiticity_error"],
               -row["minimum_eigenvalue"],row["maximum_distance_increase"])>1e-9:
            raise ArithmeticError(f"Physical validation failed: {row}")
        curves.append(values)
        checks.append(row)
    curves = np.asarray(curves)
    assert np.all(curves[:,-1]<EPSILON)
    assert sha(SOURCE/"curves.npz")==source_hash
    assert sha(checkpoint)==source_protocol["checkpoint_sha256"]
    np.savez_compressed(OUT/"curves.npz",times=times,trace_distances=curves,hitting_times=hitting,
        initial_states=saved["initial_states"],nn_angles=saved["nn_angles"],
        random_theta=saved["random_theta"],random_phi=saved["random_phi"],gibbs=saved["gibbs"])
    summary = {"status":"completed","n":4,"epsilon":EPSILON,"horizon":horizon,
        "hitting_times":{"nn":float(hitting[0]),"zero":float(hitting[1]),"mixed":float(hitting[2]),
            "random_median":float(np.median(hitting[3:])),"random_min":float(hitting[3:].min()),
            "random_max":float(hitting[3:].max()),"random_q05_q95":np.quantile(hitting[3:],[.05,.95]).tolist()},
        "nn_faster_than_random_count":int(np.sum(hitting[0]<hitting[3:])),
        "all_states_crossed_threshold":True,"old_data_and_weights_unchanged":True,
        "checks":checks,"wall_seconds":time.perf_counter()-started}
    write(OUT/"summary.json",summary)
    render(OUT)
    print(json.dumps({k:summary[k] for k in ["hitting_times","nn_faster_than_random_count","horizon","wall_seconds"]},indent=2))


if __name__=="__main__":
    main()
