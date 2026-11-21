"""Generate reproducible, grouped teacher data; no NN is constructed or trained.

Run from the project: python -m warmstart.generate_data --stage pilot|dataset
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.stats import qmc


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["hx_over_J", "hz_over_J", "beta_J"]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_hashes():
    names = ["warmstart/physics.py", "warmstart/teacher.py", "warmstart/data.py",
             "warmstart/generate_data.py"]
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in names}


def validate_config(config):
    """Fail closed: this version implements only the recorded physical recipe."""
    p = config["physics"]
    expected = {"family": "uniform_nearest_neighbor_mixed_field_ising", "boundary": "open",
                "coupling_J": 1.0, "training_n": 3, "sampler": "gaussian_kms_v1",
                "proposal_normalization": "local_xyz_over_sqrt_3n",
                "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)"}
    for key, value in expected.items():
        if p.get(key) != value:
            raise ValueError(f"Unsupported physics convention {key}: {p.get(key)!r}")
    if config["control"]["ansatz"] != "same_Ry_angle_on_every_site":
        raise ValueError("Only the shared Ry ansatz is implemented")
    if not 0 < p["trace_distance_epsilon"] < 1:
        raise ValueError("Invalid tolerance")
    bounds = np.array([config["input_bounds"][name] for name in FEATURES])
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Invalid parameter bounds")


def make_design(config, stage):
    """Freeze all instance IDs and group splits before any teacher optimization."""
    bounds = np.array([config["input_bounds"][name] for name in FEATURES])
    seed = config["seed"]
    design = []
    if stage == "pilot":
        pilot = config["data"]["development_pilot"]
        if pilot["box_corners"] != 8:
            raise ValueError("The three-dimensional box has eight corners")
        corners = np.array(list(itertools.product(*bounds)))
        interior = qmc.scale(qmc.LatinHypercube(3, seed=seed).random(pilot["interior_points"]),
                             bounds[:, 0], bounds[:, 1])
        # Corners at two temperatures share four physical field-pair groups.
        groups = {}
        for i, point in enumerate(np.vstack([corners, interior])):
            pair = tuple(point[:2])
            if pair not in groups:
                groups[pair] = f"development_h{len(groups):03d}"
            design.append({"id": f"development_{i:04d}", "group_id": groups[pair],
                           "split": "development", "parameters": dict(zip(FEATURES, point.tolist()))})
    else:
        counts = config["data"]["field_pairs"]
        total = sum(counts.values())
        pairs = qmc.scale(qmc.LatinHypercube(2, seed=seed+1).random(total),
                          bounds[:2, 0], bounds[:2, 1])
        rng = np.random.default_rng(seed+2)
        order = rng.permutation(total)
        beta_values = config["data"]["beta_J_values"]
        if any(not bounds[2, 0] <= beta <= bounds[2, 1] for beta in beta_values):
            raise ValueError("Temperature nodes lie outside the configured domain")
        offset = 0
        for split in ["train", "validation", "test"]:
            for j, pair_index in enumerate(order[offset:offset+counts[split]]):
                hx, hz = pairs[pair_index]
                for b, beta in enumerate(beta_values):
                    design.append({"id": f"{split}_h{j:03d}_b{b:02d}",
                                   "group_id": f"{split}_h{j:03d}", "split": split,
                                   "parameters": dict(zip(FEATURES, [float(hx), float(hz), float(beta)]))})
            offset += counts[split]
    return design


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def solve_job(item, config):
    from .teacher import solve_instance
    result = solve_instance(item["parameters"], config)
    return {**result, **item, "n": config["physics"]["training_n"],
            "epsilon": config["physics"]["trace_distance_epsilon"]}


def pack_records(folder, records, splits):
    compact = []
    curves = {}
    for record in records:
        item = dict(record)
        curve = item.pop("grid_curve", None)
        if curve:
            curves[item["id"] + "_angles"] = np.array(curve["angles"], dtype=np.float64)
            curves[item["id"] + "_times"] = np.array(curve["times"], dtype=np.float64)
        compact.append(item)
    (folder/"instances.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in compact))
    if curves:
        np.savez_compressed(folder/"teacher_curves.npz", **curves)
    for split in splits:
        subset = [r for r in records if r["split"] == split]
        arrays = {
            "features": np.array([[r["parameters"][f] for f in FEATURES] for r in subset], dtype=np.float64),
            "theta": np.array([r["theta_star"] for r in subset], dtype=np.float64),
            "teacher_time": np.array([r["t_star"] for r in subset], dtype=np.float64),
            "id": np.array([r["id"] for r in subset], dtype=str),
            "group_id": np.array([r["group_id"] for r in subset], dtype=str),
        }
        np.savez_compressed(folder/f"{split}.npz", **arrays)
        with (folder/f"{split}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "group_id", *FEATURES, "theta_radians", "teacher_time"])
            for r in subset:
                writer.writerow([r["id"], r["group_id"], *[r["parameters"][f] for f in FEATURES],
                                 r["theta_star"], r["t_star"]])


def generate(config, stage, workers=2):
    validate_config(config)
    folder = ROOT/"data"/("teacher_pilot_v1" if stage == "pilot" else "shared_ry_n3_v1")
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"records").mkdir(exist_ok=True)
    config_hash = canonical_hash(config)
    fingerprints = source_hashes()
    design = make_design(config, stage)
    design_hash = canonical_hash(design)
    manifest_path = folder/"manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous:
        for key, value in [("config_sha256", config_hash), ("design_sha256", design_hash),
                           ("source_fingerprints", fingerprints)]:
            if previous.get(key) != value:
                raise ValueError(f"Existing data have a different {key}; use a new version directory")
    if stage == "dataset":
        pilot_path = ROOT/"data/teacher_pilot_v1/manifest.json"
        pilot = json.loads(pilot_path.read_text())
        if pilot["status"] != "ready" or pilot["config_sha256"] != config_hash:
            raise ValueError("A ready pilot with this exact configuration is required first")
        pilot_design = json.loads((pilot_path.parent/"design.json").read_text())
        pilot_pairs = {(x["parameters"][FEATURES[0]], x["parameters"][FEATURES[1]]) for x in pilot_design}
        final_pairs = {(x["parameters"][FEATURES[0]], x["parameters"][FEATURES[1]]) for x in design}
        if pilot_pairs & final_pairs:
            raise ValueError("Development field pairs overlap the final dataset")
    splits = ["development"] if stage == "pilot" else ["train", "validation", "test"]
    counts = {split: sum(r["split"] == split for r in design) for split in splits}
    manifest = {
        "schema_version": 1, "status": "generating", "study_date": "2026-11-13",
        "stage": stage, "features": FEATURES, "config": config, "config_sha256": config_hash,
        "design_sha256": design_hash, "source_fingerprints": fingerprints,
        "counts": counts, "splits": {s: f"{s}.npz" for s in splits},
        "split_group_constraint": "Each (hx_over_J,hz_over_J) field pair belongs to one split; all beta values remain together",
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "global_optimum_certified": False, "nn_trained": False,
        "test_policy": "Numerical validity/schema audits only; no test performance used for model selection",
    }
    write_json(manifest_path, manifest)
    write_json(folder/"design.json", design)
    started = time.perf_counter()
    completed = {}
    pending = []
    for item in design:
        path = folder/"records"/(item["id"]+".json")
        if path.exists():
            r = json.loads(path.read_text())
            if r.get("config_sha256") != config_hash or r["parameters"] != item["parameters"]:
                raise ValueError(f"Cached record mismatch: {item['id']}")
            completed[item["id"]] = r
        else:
            pending.append(item)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(solve_job, item, config): item for item in pending}
        for future in as_completed(futures):
            item = futures[future]
            try:
                record = future.result()
            except Exception as error:
                record = {**item, "status": "rejected", "rejection_reasons": [f"{type(error).__name__}: {error}"]}
            record["config_sha256"] = config_hash
            write_json(folder/"records"/(item["id"]+".json"), record)
            completed[item["id"]] = record
            n = len(completed)
            if stage == "pilot" or n % 16 == 0 or n == len(design) or record["status"] != "accepted":
                print(f"{stage}: {n}/{len(design)}; {item['id']} {record['status']}; "
                      f"elapsed {time.perf_counter()-started:.1f}s", flush=True)
    ordered = [completed[item["id"]] for item in design]
    rejected = [r for r in ordered if r["status"] != "accepted"]
    manifest["rejected_count"] = len(rejected)
    manifest["generation_wall_seconds_this_invocation"] = time.perf_counter()-started
    (folder/"rejected.jsonl").write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in rejected))
    if rejected:
        manifest["status"] = "needs_review"
        write_json(manifest_path, manifest)
        raise RuntimeError(f"{len(rejected)} teacher records rejected; no ready training arrays exported")
    pack_records(folder, ordered, splits)
    manifest["status"] = "generated_pending_audit"
    write_json(manifest_path, manifest)
    if stage == "dataset":
        from .data import audit_dataset
        audit = audit_dataset(folder)
    else:
        if len(ordered) != 16 or any(not np.isfinite(r["t_star"]) or r["t_star"] <= 0 for r in ordered):
            raise RuntimeError("Pilot counts/times invalid")
        audit = {"passed": True, "counts": counts, "scope": "development teacher quality checks"}
    write_json(folder/"audit.json", audit)
    manifest["status"] = "ready"
    manifest["accepted_count"] = len(ordered)
    manifest["artifacts_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                     for path in sorted(folder.iterdir())
                                     if path.is_file() and path.name not in ["manifest.json"]}
    write_json(manifest_path, manifest)
    print(f"Ready: {folder}; counts={counts}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pilot", "dataset"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/pilot_v1.json")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 4:
        parser.error("Use one to four CPU workers for this local pilot")
    generate(json.loads(args.config.read_text()), args.stage, args.workers)


if __name__ == "__main__":
    main()
