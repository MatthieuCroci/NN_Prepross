"""Generate the complete grouped n=4 edge/bulk teacher dataset locally.

Run from the project: python3 -m warmstart.edge_bulk.generate_data --workers 2
No network is trained and no final-test performance statistics are calculated.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy
from scipy.stats import qmc

from .data import (FEATURE_NAMES, TARGET_NAMES, SPLITS, audit_dataset,
                   canonical_hash, normalize_features, shared_time_from_record)


ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = (
    "warmstart/physics.py", "warmstart/teacher.py",
    "warmstart/edge_bulk/controls.py", "warmstart/edge_bulk/teacher.py",
    "warmstart/edge_bulk/data.py", "warmstart/edge_bulk/generate_data.py",
)
BLAS_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCE_NAMES}


def validate_config(config):
    """Reject an unsupported task before assigning IDs or generating labels."""
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ValueError("Only schema_version=1 is supported")
    expected = {
        "family": "uniform_nearest_neighbor_mixed_field_ising", "boundary": "open",
        "coupling_J": 1, "training_n": 4, "sampler": "gaussian_kms_v1",
        "proposal_normalization": "local_xyz_over_sqrt_3n",
        "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)",
    }
    for name, value in expected.items():
        if config["physics"].get(name) != value:
            raise ValueError("Unsupported physics convention: " + name)
    control = config["control"]
    if (control.get("ansatz") != "edge_bulk_Ry_n4"
            or control.get("initial_state") != "all_zero_pure_product"
            or control.get("output_names") != list(TARGET_NAMES)
            or control.get("site_angle_indices") != [0, 1, 1, 0]
            or control.get("output_dimension") != 2):
        raise ValueError("This generator requires the two-angle edge/bulk Ry control")
    epsilon = config["physics"]["trace_distance_epsilon"]
    if type(epsilon) not in (int, float) or not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("Invalid trace-distance tolerance")
    if config["teacher"].get("objective") != "actual_trace_distance_hitting_time":
        raise ValueError("Teacher objective must be actual trace-distance hitting time")
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32 - 2:
        raise ValueError("Design seed must be an integer in [0,2**32-2)")
    bounds = np.asarray([config["input_bounds"][name] for name in FEATURE_NAMES], dtype=float)
    normalize_features(bounds[:, 0], config["input_bounds"])
    pairs, betas = config["data"]["field_pairs"], config["data"]["beta_J_values"]
    if (set(pairs) != set(SPLITS)
            or any(type(value) is not int or value < 1 for value in pairs.values())):
        raise ValueError("Positive field-pair counts are required for all three splits")
    if (not isinstance(betas, list) or not betas
            or any(type(value) not in (int, float) or not np.isfinite(value) for value in betas)
            or len(set(betas)) != len(betas)
            or any(not bounds[2, 0] <= value <= bounds[2, 1] for value in betas)):
        raise ValueError("Temperature nodes must be distinct, finite and inside the domain")
    if config["data"].get("split_group") != ["hx_over_J", "hz_over_J"]:
        raise ValueError("All temperatures must be grouped by Hamiltonian field pair")


def make_design(config):
    """Return a deterministic full design, with splits fixed before teacher search."""
    validate_config(config)
    limits = np.asarray([config["input_bounds"][name] for name in FEATURE_NAMES], dtype=float)
    counts = config["data"]["field_pairs"]
    total = sum(counts.values())
    pairs = qmc.scale(qmc.LatinHypercube(2, seed=config["seed"] + 1).random(total),
                      limits[:2, 0], limits[:2, 1])
    order = np.random.default_rng(config["seed"] + 2).permutation(total)
    design, offset = [], 0
    for split in SPLITS:
        for index, pair_index in enumerate(order[offset:offset + counts[split]]):
            hx, hz = pairs[pair_index]
            for beta_index, beta in enumerate(config["data"]["beta_J_values"]):
                design.append({
                    "id": f"{split}_h{index:03d}_b{beta_index:02d}",
                    "group_id": f"{split}_h{index:03d}", "split": split,
                    "parameters": dict(zip(FEATURE_NAMES, [float(hx), float(hz), float(beta)])),
                })
        offset += counts[split]
    return design


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_jsonl(path, records):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    temporary.replace(path)


def solve_job(item, config):
    """Worker entry point; the teacher itself does not perform file I/O."""
    from .teacher import solve_instance
    solved = solve_instance(item["parameters"], config)
    if not isinstance(solved, dict) or solved.get("status") not in ("accepted", "rejected"):
        raise ValueError("Teacher must return an accepted/rejected record")
    return {**solved, **item, "n": 4, "epsilon": config["physics"]["trace_distance_epsilon"]}


def pack_records(folder, records):
    """Export accepted records without filtering any scheduled instance."""
    if any(record.get("status") != "accepted" for record in records):
        raise ValueError("Rejected records must not be exported as training arrays")
    _write_jsonl(folder / "instances.jsonl", records)
    for split in SPLITS:
        subset = [record for record in records if record["split"] == split]
        arrays = {
            "features": np.asarray([[record["parameters"][name] for name in FEATURE_NAMES]
                                    for record in subset], dtype=np.float64),
            "theta": np.asarray([record["theta_star"] for record in subset], dtype=np.float64),
            "teacher_time": np.asarray([record["t_star"] for record in subset], dtype=np.float64),
            "shared_time": np.asarray([shared_time_from_record(record) for record in subset], dtype=np.float64),
            "id": np.asarray([record["id"] for record in subset], dtype=str),
            "group_id": np.asarray([record["group_id"] for record in subset], dtype=str),
        }
        path = folder / f"{split}.npz"
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
        path = folder / f"{split}.csv"
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "group_id", *FEATURE_NAMES, *TARGET_NAMES, "teacher_time", "shared_time"])
            for i, record in enumerate(subset):
                writer.writerow([record["id"], record["group_id"], *arrays["features"][i],
                                 *arrays["theta"][i], arrays["teacher_time"][i], arrays["shared_time"][i]])
        temporary.replace(path)


def _cached_record_matches(record, item, config_hash, fingerprints, config):
    return (all(record.get(key) == item[key] for key in ("id", "group_id", "split", "parameters"))
            and record.get("config_sha256") == config_hash
            and record.get("source_fingerprints") == fingerprints
            and record.get("n") == 4
            and record.get("epsilon") == config["physics"]["trace_distance_epsilon"]
            and record.get("status") in ("accepted", "rejected"))


def generate(config, workers=2, retry_rejected=False):
    """Generate/resume all examples, rejecting unresolved failures before export."""
    validate_config(config)
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use one to four local worker processes")
    folder = (ROOT / config.get("dataset", "data/edge_bulk_n4_v1")).resolve()
    if not folder.is_relative_to((ROOT / "data").resolve()):
        raise ValueError("Dataset directory must lie under this project's data/")
    config_hash, fingerprints = canonical_hash(config), source_hashes()
    design = make_design(config)
    design_hash = canonical_hash(design)
    manifest_path = folder / "manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous:
        for key, expected in (("config_sha256", config_hash), ("design_sha256", design_hash),
                              ("source_fingerprints", fingerprints)):
            if previous.get(key) != expected:
                raise ValueError(f"Existing data have a different {key}; use a new dataset version")
        if previous.get("status") == "ready":
            audit_dataset(folder)
            print(f"Already ready and unchanged: {folder}; counts={previous['counts']}", flush=True)
            return previous
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("Refusing an existing nonempty dataset directory without a matching manifest")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "records").mkdir(exist_ok=True)
    counts = {split: sum(item["split"] == split for item in design) for split in SPLITS}
    manifest = {
        "schema_version": 1, "status": "generating", "study_date": "2026-11-13",
        "dataset_type": "edge_bulk_n4", "features": list(FEATURE_NAMES), "targets": list(TARGET_NAMES),
        "config": config, "config_sha256": config_hash, "design_sha256": design_hash,
        "source_fingerprints": fingerprints, "counts": counts,
        "splits": {split: f"{split}.npz" for split in SPLITS},
        "split_group_constraint": "Each field pair belongs to one split; all beta values remain together",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "workers": workers,
                        "worker_blas_thread_limits": {name: "1" for name in BLAS_VARIABLES}},
        "global_optimum_certified": False, "nn_trained": False,
        "test_policy": "Numerical/schema audits only; no test performance statistics or model selection",
    }
    write_json(manifest_path, manifest)
    write_json(folder / "design.json", design)
    started = time.perf_counter()
    completed, pending = {}, []
    try:
        for item in design:
            path = folder / "records" / (item["id"] + ".json")
            if path.exists():
                record = json.loads(path.read_text())
                if not _cached_record_matches(record, item, config_hash, fingerprints, config):
                    raise ValueError("Cached record differs from frozen specification: " + item["id"])
                if record["status"] == "rejected" and retry_rejected:
                    attempts = folder / "prior_rejected_attempts"
                    attempts.mkdir(exist_ok=True)
                    payload = path.read_bytes()
                    digest = hashlib.sha256(payload).hexdigest()
                    preserved = attempts / f"{item['id']}.{digest}.json"
                    if not preserved.exists():
                        preserved.write_bytes(payload)
                    pending.append(item)
                else:
                    completed[item["id"]] = record
            else:
                pending.append(item)
        manifest["cached_records_this_invocation"] = len(completed)
        manifest["scheduled_records_this_invocation"] = len(pending)
        write_json(manifest_path, manifest)
        # Spawn workers after setting their inherited environment; each imports
        # NumPy/SciPy with one BLAS thread. Restore the caller's environment later.
        old_environment = {name: os.environ.get(name) for name in BLAS_VARIABLES}
        try:
            for name in BLAS_VARIABLES:
                os.environ[name] = "1"
            if pending:
                with ProcessPoolExecutor(max_workers=workers,
                                         mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = {pool.submit(solve_job, item, config): item for item in pending}
                    for future in as_completed(futures):
                        item = futures[future]
                        try:
                            record = future.result()
                        except Exception as error:
                            record = {**item, "status": "rejected", "n": 4,
                                      "epsilon": config["physics"]["trace_distance_epsilon"],
                                      "rejection_reasons": [f"{type(error).__name__}: {error}"]}
                        record["config_sha256"] = config_hash
                        record["source_fingerprints"] = fingerprints
                        write_json(folder / "records" / (item["id"] + ".json"), record)
                        completed[item["id"]] = record
                        count = len(completed)
                        if count % 8 == 0 or count == len(design) or record["status"] != "accepted":
                            print(f"dataset: {count}/{len(design)}; {item['id']} {record['status']}; "
                                  f"elapsed {time.perf_counter()-started:.1f}s", flush=True)
        finally:
            for name, original in old_environment.items():
                if original is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = original
        if source_hashes() != fingerprints or canonical_hash(config) != config_hash:
            raise RuntimeError("Teacher sources or configuration changed during generation")
        ordered = [completed[item["id"]] for item in design]
        rejected = [record for record in ordered if record["status"] != "accepted"]
        _write_jsonl(folder / "rejected.jsonl", rejected)
        manifest.update(rejected_count=len(rejected),
                        generation_wall_seconds_this_invocation=time.perf_counter() - started)
        if rejected:
            manifest["status"] = "needs_review"
            write_json(manifest_path, manifest)
            raise RuntimeError(f"{len(rejected)} rejected records; no ready training arrays exported")
        pack_records(folder, ordered)
        manifest["status"] = "generated_pending_audit"
        write_json(manifest_path, manifest)
        audit = audit_dataset(folder)
        write_json(folder / "audit.json", audit)
        manifest.update(status="ready", accepted_count=len(ordered))
        manifest["artifacts_sha256"] = {
            str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*"))
            if path.is_file() and path != manifest_path and not path.name.endswith(".tmp")
        }
        write_json(manifest_path, manifest)
        audit_dataset(folder)
        print(f"Ready: {folder}; counts={counts}", flush=True)
        return manifest
    except Exception as error:
        if manifest["status"] != "needs_review":
            manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        write_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/edge_bulk_n4_v1.json")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retry-rejected", action="store_true",
                        help="Retry rejected records under the unchanged specification, preserving prior attempts")
    args = parser.parse_args()
    generate(json.loads(args.config.read_text()), workers=args.workers,
             retry_rejected=args.retry_rejected)


if __name__ == "__main__":
    main()
