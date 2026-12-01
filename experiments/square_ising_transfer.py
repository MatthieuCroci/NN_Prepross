"""Reproduce the exact fast-to-cold warm-start pilot from the repository root.

python3 experiments/square_ising_transfer.py [pilot|teachers|fit|test|report|all]
Data and checkpoints are stored under results/square_ising_transfer_v1.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

for key in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/square-ising-mpl")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from warmstart.square_ising.audit import audit_solver
from warmstart.square_ising.ckg import SquareCKG, grid_edges
from warmstart.square_ising.preparation import (baselines, fixed_time_trace_objective, mean_field,
                                                optimize_preparation, phase_balanced)

OUT = ROOT / "results/square_ising_transfer_v1"
EPS = 0.01
COLS = (2, 3)
COUNTS = {"pilot": (3, 3), "train": (16, 8), "validation": (4, 4), "test": (8, 8)}
START = {"pilot": 11000, "train": 22000, "validation": 33000, "test": 44000}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def make_cases(split):
    for cols, count in zip(COLS, COUNTS[split]):
        edges = grid_edges(2, cols)
        for i in range(count):
            seed = START[split] + 100*cols + i
            rng = np.random.default_rng(seed)
            bonds = rng.uniform(.7, 1.3, len(edges))
            fields = rng.uniform(.05, .45, 2*cols)
            if split == "pilot":
                temps = [1.]
            elif split == "test":
                temps = [.25, 1.]
            else:
                temps = [rng.uniform(.16,.27), rng.uniform(.32,.43)]
            for b, beta in enumerate(temps):
                yield dict(key=f"{split}_{2*cols}_{i:02}_{b}", split=split, rows=2, cols=cols,
                           seed=seed, bonds=bonds.tolist(), fields=fields.tolist(), beta=float(beta))


def filename(case):
    return OUT / "cases" / (case["key"] + ".json")


def adjacency(c):
    j = np.zeros((2*c["cols"], 2*c["cols"]))
    for (a,b), value in zip(grid_edges(c["rows"], c["cols"]), c["bonds"]):
        j[a,b] = j[b,a] = value
    return j


def xz(params):
    r, theta = np.asarray(params).T
    return np.column_stack((r*np.sin(theta), r*np.cos(theta)))


def angles(xz_values):
    x,z = np.asarray(xz_values).T
    return np.column_stack((np.minimum(1, np.hypot(x,z)), np.arctan2(x,z)))


def measure(fn, repetitions=9):
    fn()
    samples = []
    for _ in range(repetitions):
        start = perf_counter()
        fn()
        samples.append(perf_counter()-start)
    return statistics.median(samples)


def run_case(c, model=None):
    dest = filename(c)
    if dest.exists() and c["split"] != "test":
        saved = json.loads(dest.read_text())
        if any(saved.get(key) != value for key, value in c.items()):
            raise ValueError(f"Cached Hamiltonian differs from requested case: {dest}")
        return saved
    j, g, beta = adjacency(c), np.array(c["fields"]), c["beta"]
    t0 = perf_counter()
    solver = SquareCKG(c["rows"], c["cols"], np.array(c["bonds"]), g, beta)
    c["solver_seconds"] = perf_counter() - t0
    c["diagnostics"] = {k:float(v) for k,v in solver.diagnostics.items()}
    if c["key"] in ("pilot_4_00_0", "train_4_00_0"):
        c["independent_validation"] = audit_solver(solver,2,c["cols"],j,g,beta)
    preparations = baselines(j,g,beta)
    mf = mean_field(j,g,beta)
    c["mean_field_xz"] = xz(mf).tolist()
    is_teacher = c["split"] != "test"
    if c["split"] in ("train", "validation"):
        preparations = {k:preparations[k] for k in ("mean_field", "all_up")}
    times = {key:float(solver.crossing(rho,EPS)) for key,rho in preparations.items()}
    if is_teacher:
        t0 = perf_counter()
        params, diagnostics = optimize_preparation(
            j, g, beta, fixed_time_trace_objective(solver,times["mean_field"]),
            seed=c["seed"], starts=4 if c["split"]=="pilot" else 2,
            maxiter=90 if c["split"]=="pilot" else 65)
        c["optimizer_seconds"] = perf_counter() - t0
        preparations["optimized"] = phase_balanced(params)
        times["optimized"] = float(solver.crossing(preparations["optimized"], EPS))
        c.update(teacher_xz=xz(params).tolist(), optimization=diagnostics)
    else:
        from warmstart.square_ising.network import predict
        def inference():
            return predict(model, j, g, beta, xz(mean_field(j,g,beta)))
        pred = inference()
        c["nn_xz"] = np.asarray(pred).tolist()
        preparations["nn"] = phase_balanced(angles(pred))
        times["nn"] = float(solver.crossing(preparations["nn"], EPS))
        c["inference_seconds_including_mf"] = measure(inference)
        c["mf_classical_seconds"] = measure(lambda: mean_field(j,g,beta))
    c["crossings"] = times
    c["initial_distances"] = {}
    c["crossing_errors"] = {}
    for key, rho in preparations.items():
        coeff = solver.coefficients(rho)
        c["initial_distances"][key] = float(solver.distance(coeff,0.))
        if times[key] > 0:
            c["crossing_errors"][key] = abs(float(solver.distance(coeff,times[key]))-EPS)
    if max(c["crossing_errors"].values(), default=0.) > 1e-7:
        raise ArithmeticError(f"Unresolved threshold: {c['key']}")
    save(dest,c)
    print(c["key"], {k:round(v,3) for k,v in times.items()}, flush=True)
    return c


def checked_pilot():
    cases = [json.loads(filename(c).read_text()) for c in make_cases("pilot")]
    reductions = {str(2*cols):[1-c["crossings"]["optimized"]/c["crossings"]["mean_field"]
                    if c["crossings"]["mean_field"]>0 else 0
                    for c in cases if c["cols"]==cols] for cols in COLS}
    passed = all(np.median(v)>=.10 for v in reductions.values()) and sum(
        x>1e-6 for v in reductions.values() for x in v)>=4
    gate = dict(passed=bool(passed), reductions=reductions,
                criterion="Median reduction >=10% on each lattice and a strict win in >=4 of 6 cases.")
    save(OUT/"pilot_gate.json",gate)
    return passed


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["pilot","teachers","fit","test","report","all"],default="all",nargs="?")
    parser.add_argument("--output",type=Path,default=OUT,help="Directory for this experiment's case records and outputs")
    args = parser.parse_args()
    OUT = args.output.resolve()
    for stage in (["pilot","teachers","fit","test","report"] if args.stage=="all" else [args.stage]):
        if stage == "pilot":
            for c in make_cases("pilot"):
                run_case(c)
            print("Cold pilot gate:", checked_pilot(), flush=True)
        elif stage == "report":
            from warmstart.square_ising.report import make_report
            make_report(OUT)
        elif not checked_pilot():
            print("Training gate closed. Run report for the cold pilot.",flush=True)
            continue
        elif stage == "teachers":
            for split in ("train","validation"):
                for c in make_cases(split):
                    run_case(c)
        elif stage == "fit":
            from warmstart.square_ising.network import TrainingCase, fit_network, save_model
            def examples(split):
                rows=[]
                for c in make_cases(split):
                    saved=json.loads(filename(c).read_text())
                    rows.append(TrainingCase(adjacency(c),np.asarray(c["fields"]),c["beta"],
                                np.asarray(saved["mean_field_xz"]),np.asarray(saved["teacher_xz"])))
                return rows
            t0=perf_counter()
            model,history=fit_network(examples("train"),examples("validation"),seed=719, beta_max=.43)
            save_model(model,OUT/"model.pt")
            save(OUT/"fit.json",dict(seconds=perf_counter()-t0,metadata=model.training_metadata,history=history))
        elif stage == "test":
            from warmstart.square_ising.network import load_model
            model=load_model(OUT/"model.pt")
            for c in make_cases("test"):
                run_case(c,model)


if __name__ == "__main__":
    main()
