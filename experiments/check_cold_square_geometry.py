"""Post-hoc control using the frozen network's correction on uniform lattices.

Run after cold_square_size_transfer.py using the same output directory.
"""
import argparse
import json
from pathlib import Path

from cold_square_size_transfer import (BETA, EPS, OUT, adjacency, angles, build,
                                       cases, file_hash, load_model, mean_field,
                                       phase_balanced, predict, save, xz)
import numpy as np
import torch

from warmstart.square_ising.constant import _bloch, _coordinates
from warmstart.square_ising.network import _features, _tensor


def clean_offset(model, case):
    uniform = dict(case, bonds=[1.] * len(case["bonds"]), fields=[.25] * case["n"])
    j, g = adjacency(uniform), np.array(uniform["fields"])
    mf = xz(mean_field(j, g, BETA))
    features, _ = _features(j, g, BETA, mf)
    with torch.inference_mode():
        offset = np.array(model.head(torch.tanh(model.hidden(_tensor(features)))).tolist())
    clean_prediction = _bloch(_coordinates(mf) + offset)
    error = float(np.max(np.abs(clean_prediction - predict(model, j, g, BETA, mf))))
    if error > 1e-12:
        raise ArithmeticError(f"Clean control does not reproduce the frozen model: {error}")
    return offset, error


def summary(rows):
    def times(name):
        return np.asarray([row[name] for row in rows])

    def paired(first, second):
        a, b = times(first), times(second)
        mask = b > 0
        reductions = 100 * (1 - a[mask] / b[mask])
        return dict(wins=int(np.count_nonzero(a < b - 1e-7)),
                    ties=int(np.count_nonzero(np.abs(a-b) <= 1e-7)),
                    median_paired_saving_percent=float(np.median(reductions)) if len(reductions) else None,
                    defined_ratios=int(mask.sum()))
    return dict(count=len(rows),
                median_times={k:float(np.median(times(k))) for k in ("geometry", "cold_nn", "mean_field")},
                cold_nn_vs_geometry=paired("cold_nn", "geometry"),
                geometry_vs_cold_nn=paired("geometry", "cold_nn"),
                geometry_vs_mean_field=paired("geometry", "mean_field"))


def run(out):
    checkpoint = out / "cold_model.pt"
    checksum = file_hash(checkpoint)
    if checksum != json.loads((out / "fit.json").read_text())["frozen_checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint checksum differs from original fit")
    model = load_model(checkpoint)
    clean, records = {}, {}
    for spec in cases("test"):
        row = json.loads((out / "cases" / (spec["key"] + ".json")).read_text())
        if any(row[k] != v for k, v in spec.items()):
            raise ValueError(f"Test Hamiltonian does not match the saved record: {spec['key']}")
        n = spec["n"]
        if n not in clean:
            clean[n] = clean_offset(model, spec)
            records[n] = []
        mf = xz(mean_field(adjacency(spec), spec["fields"], BETA))
        corrected = _bloch(_coordinates(mf) + clean[n][0])
        sampler = build(spec)
        predictions = {"geometry": corrected, "mean_field": mf,
                       "cold_nn": predict(model, adjacency(spec), spec["fields"], BETA, mf)}
        crossings = {k:sampler.crossing(phase_balanced(angles(v)), EPS) for k,v in predictions.items()}
        for name in ("cold_nn","mean_field"):
            if not np.isclose(crossings[name], row["crossings"][name], atol=1e-7, rtol=1e-9):
                raise ArithmeticError(f"Original crossing failed reproduction: {spec['key']}, {name}")
        records[n].append(dict(seed=spec["seed"], **crossings))
    data = dict(post_hoc=True, epsilon=EPS, beta=BETA, clean_J=1., clean_g=.25,
                frozen_checkpoint_sha256=checksum, definition=(
                    "At each lattice size, take sitewise offsets from the original frozen head on a "
                    "uniform reference and add them to each test instance's own radial mean-field chart. "
                    "Times use the same test Hamiltonian's Gaussian CKG generator in each comparison."),
                by_size={n:dict(clean_site_offsets=offset.tolist(), clean_prediction_error=err,
                                summary=summary(records[n]), cases=records[n])
                         for n,(offset,err) in clean.items()})
    save(out / "geometry_check.json", data)
    for n in clean:
        print(n,data["by_size"][n]["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
