"""Assemble a new dataset version after uniform numerical refinement of rejects.

Original accepted labels and every original record byte are preserved. The v2
configuration describes the assembly protocol, not the original calculations.
No neural network predictions or test performance statistics are calculated.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

from .data import audit_dataset, canonical_hash
from .generate_data import (BLAS_VARIABLES, ROOT, SOURCE_NAMES, SPLITS,
                            _cached_record_matches, _write_jsonl, make_design,
                            pack_records, validate_config, write_json)


NEW_SOURCES = ("warmstart/edge_bulk/refine_teacher.py", "warmstart/edge_bulk/refine_data.py")
POLICY = {"schema_version": 1, "additional_grid_intervals": [192, 384],
          "stop_when_adjacent_grids_agree_and_winner_verified": True,
          "acceptance_tolerances": "unchanged_from_base_config",
          "supplementary_refinement": {
              "method": "Nelder-Mead", "best_distinct_seed_count": 5,
              "seed_separation_radians": 0.001, "initial_simplex_step_radians": 0.02,
              "max_iterations": 1500, "max_evaluations": 4000,
              "angle_tolerance_from_base": True, "function_tolerance_from_base": True,
              "before_first_grid": True, "after_each_grid": True}}
PROTOCOL_FIELDS = {"status", "experiment", "dataset", "output_directory",
                   "baseline_dataset", "refinement_policy"}
STAMP_FIELDS = {"config_sha256", "source_fingerprints", "assembly_origin"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(ROOT / name) for name in (*SOURCE_NAMES, *NEW_SOURCES)}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _dataset_path(name):
    path = (ROOT / name).resolve()
    _require(path.is_relative_to((ROOT / "data").resolve()), "Dataset must remain under project data/")
    return path


def validate_protocol(config, baseline_config):
    validate_config(config)
    _require(config.get("refinement_policy") == POLICY, "Unsupported refinement policy")
    _require(bool(config.get("baseline_dataset")), "Missing baseline_dataset")
    _require(config["dataset"] != config["baseline_dataset"], "Baseline and final datasets must differ")
    original = {k: v for k, v in baseline_config.items() if k not in PROTOCOL_FIELDS}
    revised = {k: v for k, v in config.items() if k not in PROTOCOL_FIELDS}
    _require(revised == original, "Refinement must preserve physics, design, teacher tolerances and training")


def read_baseline(config, fingerprints):
    """Require a completed baseline before copying or refining any records."""
    folder = _dataset_path(config["baseline_dataset"])
    manifest_bytes = (folder / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    _require(manifest.get("status") in ("needs_review", "ready"),
             "Baseline generation must finish before refinement assembly")
    if manifest["status"] == "ready":
        audit_dataset(folder)
    validate_protocol(config, manifest["config"])
    _require(canonical_hash(manifest["config"]) == manifest["config_sha256"], "Baseline configuration hash mismatch")
    for name, digest in manifest["source_fingerprints"].items():
        _require(fingerprints.get(name) == digest, "Frozen baseline source changed: " + name)
    design_bytes = (folder / "design.json").read_bytes()
    design = json.loads(design_bytes)
    _require(canonical_hash(design) == manifest["design_sha256"], "Baseline design hash mismatch")
    _require(design == make_design(config), "Refinement design differs from fixed baseline identities")
    expected_names = {item["id"] + ".json" for item in design}
    _require({path.name for path in (folder / "records").glob("*.json")} == expected_names,
             "Baseline must contain exactly every scheduled record")
    raw, records = {}, {}
    for item in design:
        payload = (folder / "records" / (item["id"] + ".json")).read_bytes()
        record = json.loads(payload)
        _require(_cached_record_matches(record, item, manifest["config_sha256"],
                                         manifest["source_fingerprints"], manifest["config"]),
                 "Baseline record provenance mismatch: " + item["id"])
        raw[item["id"]], records[item["id"]] = payload, record
    rejected = sum(r["status"] != "accepted" for r in records.values())
    _require(manifest.get("rejected_count") == rejected, "Baseline terminal rejection count mismatch")
    return folder, manifest_bytes, manifest, design_bytes, design, raw, records


def _validate_extension(record, original, baseline, policy, fingerprints):
    extension = record.get("refinement_extension", {})
    _require(original["status"] == "rejected", "Only rejected baseline records may be refined")
    for key in ("id", "group_id", "split", "parameters", "n", "epsilon", "config_sha256", "source_fingerprints"):
        _require(record.get(key) == original.get(key), "Refinement changed original identity/provenance: " + key)
    _require(extension.get("base_record_snapshot") == original, "Refinement original-record snapshot mismatch")
    _require(extension.get("base_record_canonical_sha256") == canonical_hash(original),
             "Refinement original-record canonical hash mismatch")
    _require(extension.get("extension_config") == policy
             and extension.get("extension_config_sha256") == canonical_hash(policy),
             "Refinement policy hash mismatch")
    sources = extension.get("source_fingerprints", {})
    _require(isinstance(sources, dict) and set(sources) == set(SOURCE_NAMES) | {NEW_SOURCES[0]},
             "Refinement must fingerprint every declared source")
    for name, digest in sources.items():
        _require(fingerprints.get(name) == digest, "Refinement source fingerprint mismatch: " + name)
    _require(record.get("status") in ("accepted", "rejected"), "Invalid refined record status")


def _stamp(record, original, raw, config_hash, fingerprints):
    stamped = copy.deepcopy(record)
    stamped["config_sha256"] = config_hash
    stamped["source_fingerprints"] = fingerprints
    stamped["assembly_origin"] = {
        "mode": "carried_accepted" if original["status"] == "accepted" else "refined_rejected",
        "baseline_record": "baseline_records/" + original["id"] + ".json",
        "baseline_record_sha256": hashlib.sha256(raw).hexdigest(),
        "baseline_config_sha256": original["config_sha256"],
        "baseline_source_fingerprints": original["source_fingerprints"],
        "record_config_sha256_semantics": "assembled_dataset_protocol_not_original_calculation",
    }
    return stamped


def _unstamp(record, original):
    restored = {k: copy.deepcopy(v) for k, v in record.items() if k not in STAMP_FIELDS}
    restored.update({k: original[k] for k in ("config_sha256", "source_fingerprints")})
    return restored


def _verify_assembled(record, original, raw, manifest):
    expected = _stamp(_unstamp(record, original), original, raw,
                      manifest["config_sha256"], manifest["source_fingerprints"])
    _require(record == expected, "Assembled record protocol/origin mismatch: " + original["id"])
    restored = _unstamp(record, original)
    if original["status"] == "accepted":
        _require(canonical_hash(restored) == canonical_hash(original),
                 "An accepted baseline calculation was changed: " + original["id"])
    else:
        _validate_extension(restored, original, None, manifest["config"]["refinement_policy"],
                            manifest["source_fingerprints"])


def audit_refined_dataset(dataset_dir):
    """Audit schema/bytes plus the original-versus-assembled provenance chain."""
    folder = Path(dataset_dir)
    report = audit_dataset(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    baseline_path = folder / "baseline_manifest.json"
    baseline = json.loads(baseline_path.read_text())
    provenance = manifest["assembly_provenance"]
    _require(sha(baseline_path) == provenance["baseline_manifest_sha256"], "Preserved baseline manifest hash mismatch")
    validate_protocol(manifest["config"], baseline["config"])
    _require(canonical_hash(baseline["config"]) == baseline["config_sha256"], "Preserved baseline config mismatch")
    _require(all(manifest["source_fingerprints"].get(name) == digest
                 for name, digest in baseline["source_fingerprints"].items()),
             "Assembled source provenance differs from frozen baseline")
    _require(manifest["design_sha256"] == baseline["design_sha256"], "Assembled design differs from baseline")
    _require(json.loads((folder / "design.json").read_text()) == make_design(manifest["config"]),
             "Assembled design does not match the declared deterministic sampling plan")
    _require(provenance["baseline_dataset"] == manifest["config"]["baseline_dataset"], "Baseline dataset linkage mismatch")
    records = [json.loads(line) for line in (folder / "instances.jsonl").read_text().splitlines() if line.strip()]
    design = {row["id"]: row for row in json.loads((folder / "design.json").read_text())}
    expected_files = {identifier + ".json" for identifier in design}
    for directory in ("baseline_records", "records"):
        _require({p.name for p in (folder / directory).glob("*.json")} == expected_files,
                 "Incomplete preserved/final record set")
    modes = {"carried_accepted": 0, "refined_rejected": 0}
    for record in records:
        identifier = record["id"]
        raw = (folder / "baseline_records" / (identifier + ".json")).read_bytes()
        original = json.loads(raw)
        _require(hashlib.sha256(raw).hexdigest() == provenance["baseline_record_sha256"][identifier],
                 "Preserved baseline record hash mismatch: " + identifier)
        _require(_cached_record_matches(original, design[identifier], baseline["config_sha256"],
                                         baseline["source_fingerprints"], baseline["config"]),
                 "Preserved baseline record provenance mismatch")
        _verify_assembled(record, original, raw, manifest)
        _require(json.loads((folder / "records" / (identifier + ".json")).read_text()) == record,
                 "Assembled JSONL and individual records disagree")
        modes[record["assembly_origin"]["mode"]] += 1
    _require(set(provenance["baseline_record_sha256"]) == set(design), "Baseline record hash index differs from design")
    return {**report, "assembly_provenance_passed": True, **modes}


def refine_job(record, baseline_config, policy):
    from .refine_teacher import refine_record
    return refine_record(record, baseline_config, extension_config=policy)


def assemble(config, workers=2, precomputed_records=()):
    """Resume only matching results; never publish a partial accepted subset."""
    _require(type(workers) is int and 1 <= workers <= 4, "Use one to four local workers")
    fingerprints = source_hashes()
    base_folder, base_bytes, baseline, design_bytes, design, raw, originals = read_baseline(config, fingerprints)
    folder = _dataset_path(config["dataset"])
    _require(not folder.is_relative_to(base_folder) and not base_folder.is_relative_to(folder),
             "Baseline and final dataset directories must be separate, not nested")
    manifest_path = folder / "manifest.json"
    config_hash = canonical_hash(config)
    provenance = {"baseline_dataset": config["baseline_dataset"],
                  "baseline_manifest_sha256": hashlib.sha256(base_bytes).hexdigest(),
                  "baseline_record_sha256": {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()},
                  "record_config_sha256_semantics": "assembled_dataset_protocol_not_original_calculation"}
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if previous:
        for key, value in (("config_sha256", config_hash), ("source_fingerprints", fingerprints),
                           ("assembly_provenance", provenance)):
            _require(previous.get(key) == value, "Existing assembly differs in " + key + "; use a new version")
        if previous["status"] == "ready":
            audit_refined_dataset(folder)
            return previous
    else:
        _require(not folder.exists() or not any(folder.iterdir()), "Refusing nonempty unversioned assembly directory")
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("records", "baseline_records"):
        (folder / name).mkdir(exist_ok=True)
    (folder / "baseline_manifest.json").write_bytes(base_bytes)
    (folder / "design.json").write_bytes(design_bytes)
    for identifier, payload in raw.items():
        (folder / "baseline_records" / (identifier + ".json")).write_bytes(payload)
    manifest = {k: copy.deepcopy(baseline[k]) for k in (
        "schema_version", "study_date", "dataset_type", "features", "targets", "design_sha256",
        "counts", "splits", "split_group_constraint", "global_optimum_certified", "test_policy")}
    manifest.update(status="refining_rejected_records", config=config, config_sha256=config_hash,
                    source_fingerprints=fingerprints, assembly_provenance=provenance, nn_trained=False,
                    environment={**baseline.get("environment", {}), "refinement_workers": workers})
    write_json(manifest_path, manifest)
    staged = {}
    for path in precomputed_records:
        record = json.loads(Path(path).read_text())
        identifier = record.get("id")
        _require(identifier in originals and identifier not in staged, "Unknown or duplicate precomputed record")
        _validate_extension(record, originals[identifier], baseline, config["refinement_policy"], fingerprints)
        staged[identifier] = record
    completed, pending = {}, []
    started = time.perf_counter()
    try:
        for item in design:
            identifier = item["id"]
            original = originals[identifier]
            path = folder / "records" / (identifier + ".json")
            if path.exists():
                record = json.loads(path.read_text())
                _verify_assembled(record, original, raw[identifier], manifest)
                completed[identifier] = record
            elif original["status"] == "accepted" or identifier in staged:
                record = _stamp(staged.get(identifier, original), original, raw[identifier], config_hash, fingerprints)
                write_json(path, record)
                completed[identifier] = record
            else:
                pending.append(original)
        old_environment = {key: os.environ.get(key) for key in BLAS_VARIABLES}
        try:
            for key in BLAS_VARIABLES:
                os.environ[key] = "1"
            if pending:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    futures = {pool.submit(refine_job, record, baseline["config"], config["refinement_policy"]): record for record in pending}
                    for future in as_completed(futures):
                        original = futures[future]
                        refined = future.result()
                        _validate_extension(refined, original, baseline, config["refinement_policy"], fingerprints)
                        identifier = original["id"]
                        record = _stamp(refined, original, raw[identifier], config_hash, fingerprints)
                        write_json(folder / "records" / (identifier + ".json"), record)
                        completed[identifier] = record
                        print(f"refinement: {identifier} {record['status']}; elapsed {time.perf_counter()-started:.1f}s", flush=True)
        finally:
            for key, value in old_environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        _require(source_hashes() == fingerprints and canonical_hash(config) == config_hash,
                 "Sources or configuration changed during refinement")
        _require((base_folder / "manifest.json").read_bytes() == base_bytes
                 and (base_folder / "design.json").read_bytes() == design_bytes
                 and all((base_folder / "records" / (key + ".json")).read_bytes() == value for key, value in raw.items()),
                 "Baseline bytes changed during refinement")
        ordered = [completed[item["id"]] for item in design]
        rejected = [record for record in ordered if record["status"] != "accepted"]
        _write_jsonl(folder / "rejected.jsonl", rejected)
        manifest.update(rejected_count=len(rejected), accepted_count=len(ordered)-len(rejected),
                        assembly_wall_seconds_this_invocation=time.perf_counter()-started)
        if rejected:
            manifest["status"] = "needs_review"
            raise RuntimeError(f"{len(rejected)} unresolved rejected records; no ready arrays exported")
        pack_records(folder, ordered)
        manifest["status"] = "generated_pending_audit"
        write_json(manifest_path, manifest)
        audit = audit_refined_dataset(folder)
        write_json(folder / "audit.json", audit)
        manifest.update(status="ready", carried_accepted_count=audit["carried_accepted"],
                        refined_rejected_count=audit["refined_rejected"])
        manifest["artifacts_sha256"] = {str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*"))
                                        if path.is_file() and path != manifest_path and not path.name.endswith(".tmp")}
        write_json(manifest_path, manifest)
        audit_refined_dataset(folder)
        print(f"Ready: {folder}; {len(ordered)} accepted, {audit['refined_rejected']} refined rejects", flush=True)
        return manifest
    except Exception as error:
        if manifest["status"] != "needs_review":
            manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        write_json(manifest_path, manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/edge_bulk_n4_v2.json")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--precomputed-record", type=Path, action="append", default=[])
    args = parser.parse_args()
    assemble(json.loads(args.config.read_text()), args.workers, args.precomputed_record)


if __name__ == "__main__":
    main()
