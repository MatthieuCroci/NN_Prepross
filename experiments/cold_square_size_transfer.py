"""Cold four-spin training and frozen size transfer on open 2D Ising rectangles.

Run from the repository root with python3 experiments/cold_square_size_transfer.py.
The default fits from scratch and evaluates every predetermined test case.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/square-ising-mpl")

import numpy as np

from square_ising_transfer import ROOT, EPS, adjacency, angles, measure, save, xz
from warmstart.square_ising.audit import audit_solver
from warmstart.square_ising.ckg import SquareCKG, grid_edges
from warmstart.square_ising.network import TrainingCase, fit_network, load_model, predict, save_model
from warmstart.square_ising.preparation import (baselines, fixed_time_trace_objective, mean_field,
                                                optimize_preparation, phase_balanced)

OUT = ROOT / "results/cold_square_size_transfer_v1"
WARM = ROOT / "results/square_ising_transfer_v1"
BETA = 1.0
GROUPS = (("train",4,48,61000), ("validation",4,16,62000),
          ("test",4,24,63000), ("test",6,24,64000))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases(split):
    for group,n,count,first in GROUPS:
        if group != split:
            continue
        for i in range(count):
            seed = first + i
            rng = np.random.default_rng(seed)
            edges = grid_edges(2,n//2)
            yield dict(key=f"{group}_{n}_{seed}", split=group, n=n, rows=2, cols=n//2, seed=seed,
                       bonds=rng.uniform(.7,1.3,len(edges)).tolist(),
                       fields=rng.uniform(.05,.45,n).tolist(), beta=BETA)


def h_key(c):
    return tuple(c["bonds"]), tuple(c["fields"])


def check_split():
    old = {h_key(json.loads(p.read_text())) for p in (WARM/"cases").glob("*.json")}
    current = [h_key(c) for split in ("train","validation","test") for c in cases(split)]
    if not old or len(set(current)) != len(current) or set(current) & old:
        raise ValueError("Hamiltonian split validation failed")
    return dict(training_and_validation_size=4, beta=BETA, epsilon=EPS, groups=GROUPS,
                seed_for_network=719, epochs=350, checkpoint_metric="four-spin validation Bloch MSE",
                teacher_starts=4, teacher_maxiter=90, teacher_objective="trace distance at MF crossing",
                unique_new_hamiltonians=len(current), prior_unique_hamiltonians_checked=len(old),
                previous_warm_model_sha256=file_hash(WARM/"model.pt"),
                criteria="Compare per-instance time ratios to mean field at n=4 and n=6 independently.")


def build(c):
    return SquareCKG(c["rows"],c["cols"],c["bonds"],c["fields"],BETA)


def optimize(c, solver, mf_time):
    return optimize_preparation(adjacency(c),np.asarray(c["fields"]),BETA,
             fixed_time_trace_objective(solver,mf_time),seed=c["seed"],starts=4,maxiter=90)


def make_labels(out):
    labels = {}
    for split in ("train","validation"):
        start = perf_counter()
        rows = []
        for c in cases(split):
            sampler = build(c)
            mf = mean_field(adjacency(c),c["fields"],BETA)
            mf_time = sampler.crossing(phase_balanced(mf),EPS)
            params, diag = optimize(c,sampler,mf_time)
            rows.append(dict(**c, mean_field_xz=xz(mf).tolist(), teacher_xz=xz(params).tolist(),
                             mean_field_time=mf_time, teacher_time=sampler.crossing(phase_balanced(params),EPS),
                             best_loss=diag["best_loss"]))
        labels[split]=rows
        save(out/f"{split}_labels.json",rows)
        print(f"{split}: {len(rows)} four-spin labels in {perf_counter()-start:.1f} s",flush=True)
    return labels


def fit(out,labels):
    from warmstart.square_ising.constant import fit_constant
    def dataset(rows):
        return [TrainingCase(adjacency(c),np.asarray(c["fields"]),BETA,
                np.asarray(c["mean_field_xz"]),np.asarray(c["teacher_xz"])) for c in rows]
    train,valid = dataset(labels["train"]),dataset(labels["validation"])
    start = perf_counter()
    model,history = fit_network(train,valid,beta_max=BETA,seed=719,epochs=350)
    offset = fit_constant(train)
    save_model(model,out/"cold_model.pt")
    save(out/"fit.json",dict(metadata=model.training_metadata,history=history,
                             constant_offset=offset.tolist(),seconds=perf_counter()-start,
                             frozen_checkpoint_sha256=file_hash(out/"cold_model.pt")))
    print(f"Frozen checkpoint from epoch {model.training_metadata['best_epoch']}",flush=True)


def run_test(c, cold, warm, offset, out):
    from warmstart.square_ising.constant import predict_constant
    j,g = adjacency(c), np.asarray(c["fields"])
    sampler = build(c)
    base = baselines(j,g,BETA)
    mf_xz = xz(mean_field(j,g,BETA))
    # Freeze all cheap preparations before computing the per-instance teacher.
    predictions = dict(cold_nn=predict(cold,j,g,BETA,mf_xz),warm_nn=predict(warm,j,g,BETA,mf_xz),
                       constant=predict_constant(mf_xz,offset))
    for name,pred in predictions.items():
        base[name] = phase_balanced(angles(pred))
    times = {name:sampler.crossing(rho,EPS) for name,rho in base.items()}
    start = perf_counter()
    params,diag = optimize(c,sampler,times["mean_field"])
    optimizer_seconds = perf_counter()-start
    base["optimized"] = phase_balanced(params)
    times["optimized"] = sampler.crossing(base["optimized"],EPS)
    residuals = {name:abs(sampler.distance(sampler.coefficients(rho),times[name])-EPS)
                 for name,rho in base.items() if times[name]>0}
    if max(residuals.values(),default=0)>1e-7:
        raise ArithmeticError(f"Unresolved threshold: {c['key']}")
    if c["seed"] in (63000,64000):
        c["independent_check"] = (audit_solver(sampler,2,c["cols"],j,g,BETA) if c["n"]==4 else
                                  {"quadrature_frobenius_error":sampler.quadrature_check()})
        if max(c["independent_check"].values()) > 1e-8:
            raise ArithmeticError("Independent dynamics check failed")
    c.update(crossings=times,mean_field_xz=mf_xz.tolist(),teacher_xz=xz(params).tolist(),
             predictions={k:v.tolist() for k,v in predictions.items()},
             initial_distances={k:sampler.distance(sampler.coefficients(v),0) for k,v in base.items()},
             max_crossing_residual=max(residuals.values(),default=0.),
             generator_checks=sampler.diagnostics,direct_optimizer=diag,optimizer_seconds=optimizer_seconds,
             cold_parameter_seconds=measure(lambda: predict(cold,j,g,BETA,xz(mean_field(j,g,BETA)))))
    save(out/"cases"/(c["key"]+".json"),c)
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("stage",choices=["all","labels","fit","test","report"],nargs="?",default="all")
    args = parser.parse_args()
    out = args.output.resolve()
    manifest = check_split()
    if args.stage in ("labels","all"):
        save(out/"design.json",manifest)
        make_labels(out)
    if args.stage in ("fit","test","all") and json.loads((out/"design.json").read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("Stored experiment design differs from current settings.")
    if args.stage in ("fit","all"):
        labels = {s:json.loads((out/f"{s}_labels.json").read_text()) for s in ("train","validation")}
        for split,rows in labels.items():
            if [h_key(r) for r in rows] != [h_key(r) for r in cases(split)] or any(r["beta"]!=BETA for r in rows):
                raise ValueError(f"Incorrect size, temperature or Hamiltonians in {split}")
        fit(out,labels)
    if args.stage in ("test","all"):
        meta = json.loads((out/"fit.json").read_text())
        if meta["frozen_checkpoint_sha256"] != file_hash(out/"cold_model.pt"):
            raise ValueError("Cold checkpoint changed")
        cold,warm = load_model(out/"cold_model.pt"),load_model(WARM/"model.pt")
        for n in (4,6):
            wins = 0
            for c in cases("test"):
                if c["n"]==n:
                    times = run_test(c,cold,warm,np.asarray(meta["constant_offset"]),out)
                    wins += times["cold_nn"] < times["mean_field"]-1e-7
            print(f"n={n}: frozen cold NN wins {wins}/24 against mean field",flush=True)
    if args.stage in ("report","all"):
        from warmstart.square_ising.cold_size_report import make_report
        make_report(out)


if __name__ == "__main__":
    main()
