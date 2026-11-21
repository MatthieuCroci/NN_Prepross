"""Validated, pickle-free access to the shared-Ry teacher dataset.

Features are ordered as ``(hx_over_J, hz_over_J, beta_J)``.  Loading a split
does not run the physical evaluator, select samples, or inspect performance.
``audit_dataset`` additionally checks the full dataset and its JSONL index.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Mapping

import numpy as np


FEATURE_NAMES = ("hx_over_J", "hz_over_J", "beta_J")
SPLITS = ("train", "validation", "test")
ARRAY_NAMES = frozenset(("features", "theta", "teacher_time", "id", "group_id"))


class DatasetValidationError(ValueError):
    """The dataset does not satisfy its declared schema or split contract."""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetValidationError(message)


def _bounds_array(bounds: Mapping[str, object]) -> np.ndarray:
    _check(isinstance(bounds, Mapping), "input bounds must be a mapping by feature name")
    _check(all(name in bounds for name in FEATURE_NAMES),
           f"input bounds must specify {FEATURE_NAMES}")
    try:
        raw = np.asarray([bounds[name] for name in FEATURE_NAMES])
        _check(not np.iscomplexobj(raw), "input bounds must be real")
        array = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError("input bounds must be three real [lower, upper] pairs") from exc
    _check(array.shape == (3, 2), "input bounds must be three [lower, upper] pairs")
    _check(bool(np.isfinite(array).all()), "input bounds must be finite")
    _check(bool((array[:, 1] > array[:, 0]).all()), "each upper input bound must exceed its lower bound")
    _check(bool(np.isfinite(array[:, 1] - array[:, 0]).all()), "input bound widths must be finite")
    return array


def normalize_features(x: np.ndarray, bounds: Mapping[str, object]) -> np.ndarray:
    """Map declared physical bounds to [-1, 1], without fitting or clipping.

    Accept one feature triple or an ``(N, 3)`` array.  Return float64 with the
    same shape.  Out-of-domain or nonfinite inputs raise an error.
    """
    limits = _bounds_array(bounds)
    raw = np.asarray(x)
    _check(not np.iscomplexobj(raw), "features must be real")
    try:
        features = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise DatasetValidationError("features must be numeric") from exc
    _check(features.ndim in (1, 2) and features.shape[-1] == 3,
           "features must have shape (3,) or (N, 3)")
    _check(bool(np.isfinite(features).all()), "features must be finite")
    _check(bool(((features >= limits[:, 0]) & (features <= limits[:, 1])).all()),
           "features lie outside the declared input bounds")
    return 2.0 * (features - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1.0


def _read_manifest(directory: Path, *, pending_allowed: bool = False) -> dict:
    path = directory / "manifest.json"
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Cannot read manifest.json: {exc}") from exc
    _check(isinstance(manifest, dict), "manifest.json must contain an object")
    required = {"schema_version", "status", "features", "counts", "splits", "config",
                "config_sha256", "source_fingerprints", "split_group_constraint"}
    _check(required <= manifest.keys(), f"manifest.json is missing keys: {sorted(required - manifest.keys())}")
    _check(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
           "unsupported manifest schema_version; expected 1")
    allowed = ("ready", "generated_pending_audit") if pending_allowed else ("ready",)
    _check(manifest["status"] in allowed, f"manifest status must be one of {allowed}")
    _check(manifest["features"] == list(FEATURE_NAMES), f"manifest features must be {list(FEATURE_NAMES)} in that order")
    for key in ("counts", "splits"):
        _check(isinstance(manifest[key], dict) and set(manifest[key]) == set(SPLITS),
               f"manifest {key} must specify exactly train, validation, and test")
    _check(all(type(count) is int and count > 0 for count in manifest["counts"].values()),
           "manifest counts must be positive integers")
    filenames = list(manifest["splits"].values())
    _check(all(isinstance(name, str) and name for name in filenames), "manifest split filenames must be nonempty strings")
    _check(len(set(filenames)) == len(SPLITS), "manifest split filenames must be distinct")
    for name in filenames:
        relative = Path(name)
        _check(not relative.is_absolute() and relative.suffix == ".npz" and ".." not in relative.parts,
               "split filenames must be relative .npz paths within the dataset")
        _check((directory / relative).resolve().is_relative_to(directory.resolve()),
               "split files must resolve within the dataset directory")
    config = manifest["config"]
    _check(isinstance(config, dict) and "input_bounds" in config, "manifest config must contain input_bounds")
    _bounds_array(config["input_bounds"])
    fingerprint = manifest["config_sha256"]
    _check(isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint) is not None,
           "config_sha256 must be a SHA-256 hexadecimal digest")
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _check(hashlib.sha256(canonical).hexdigest() == fingerprint.lower(),
           "config_sha256 does not match the canonical manifest config")
    sources = manifest["source_fingerprints"]
    _check(isinstance(sources, dict) and bool(sources), "source_fingerprints must be a nonempty mapping")
    _check(all(isinstance(name, str) and name and isinstance(digest, str)
               and re.fullmatch(r"[0-9a-fA-F]{64}", digest) is not None
               for name, digest in sources.items()),
           "source_fingerprints must map source names to SHA-256 hexadecimal digests")
    _check(bool(manifest["split_group_constraint"]), "split_group_constraint must describe the grouping contract")
    return manifest


def _load_split(directory: Path, split: str, manifest: dict) -> dict[str, np.ndarray]:
    path = directory / manifest["splits"][split]
    try:
        with np.load(path, allow_pickle=False) as archive:
            _check(set(archive.files) == ARRAY_NAMES,
                   f"{split}: archive arrays must be exactly {sorted(ARRAY_NAMES)}")
            arrays = {name: archive[name].copy() for name in ARRAY_NAMES}
    except (OSError, TypeError, ValueError) as exc:
        raise DatasetValidationError(f"Cannot load {split} split without pickle: {exc}") from exc
    count = manifest["counts"][split]
    for name, array in arrays.items():
        shape = (count, 3) if name == "features" else (count,)
        _check(array.shape == shape, f"{split}.{name}: expected shape {shape}, found {array.shape}")
        if name in ("features", "theta", "teacher_time"):
            _check(array.dtype == np.dtype("float64"), f"{split}.{name} must have dtype float64")
            _check(bool(np.isfinite(array).all()), f"{split}.{name} must be finite")
        else:
            _check(array.dtype.kind == "U", f"{split}.{name} must contain fixed-width Unicode strings, not object arrays")
            _check(all(value.strip() for value in array.tolist()), f"{split}.{name} must contain nonempty strings")
    _check(bool(((arrays["theta"] >= -np.pi) & (arrays["theta"] < np.pi)).all()),
           f"{split}.theta must lie in [-pi, pi)")
    _check(bool((arrays["teacher_time"] > 0).all()), f"{split}.teacher_time must be strictly positive")
    normalize_features(arrays["features"], manifest["config"]["input_bounds"])
    _check(len(set(arrays["id"].tolist())) == count, f"{split}: instance IDs must be unique")
    return arrays


def load_split(dataset_dir: str | Path, split: str) -> dict[str, np.ndarray]:
    """Load and validate one ready split using ``np.load(..., allow_pickle=False)``.

    Arrays are returned unchanged in physical units and copied out of the
    archive.  Call :func:`normalize_features` explicitly when needed.
    Cross-split leakage and the JSONL index are checked by :func:`audit_dataset`.
    """
    _check(split in SPLITS, f"split must be one of {SPLITS}")
    directory = Path(dataset_dir)
    return _load_split(directory, split, _read_manifest(directory))


def audit_dataset(dataset_dir: str | Path) -> dict:
    """Check all splits, grouped separation, declared counts, and accepted records.

    A provisional ``generated_pending_audit`` manifest is accepted here; this
    read-only function never changes it to ready.  If the generation plan
    declares field-pair counts and beta values, check those as well.  Equal
    physical feature tuples are compared exactly, independently of group IDs.
    When a JSONL record contains parameters or teacher targets, require all
    three numeric fields and exact agreement with its archive row.  Optional
    artifact fingerprints verify the actual bytes of the listed data files.
    Source fingerprints describe provenance; this audit does not assume the
    original source files are present beside a standalone dataset.
    """
    directory = Path(dataset_dir)
    manifest = _read_manifest(directory, pending_allowed=True)
    if "artifacts_sha256" in manifest:
        artifacts = manifest["artifacts_sha256"]
        _check(isinstance(artifacts, dict) and bool(artifacts),
               "artifacts_sha256 must be a nonempty mapping")
        required_artifacts = set(manifest["splits"].values()) | {"instances.jsonl"}
        _check(required_artifacts <= artifacts.keys(),
               "artifacts_sha256 must include all split archives and instances.jsonl")
        for name, expected_digest in artifacts.items():
            _check(isinstance(name, str) and name, "artifact names must be nonempty strings")
            relative = Path(name)
            _check(not relative.is_absolute() and ".." not in relative.parts
                   and (directory / relative).resolve().is_relative_to(directory.resolve()),
                   "artifact paths must remain within the dataset directory")
            _check(isinstance(expected_digest, str)
                   and re.fullmatch(r"[0-9a-fA-F]{64}", expected_digest) is not None,
                   f"artifact {name}: expected a SHA-256 hexadecimal digest")
            try:
                actual_digest = hashlib.sha256((directory / relative).read_bytes()).hexdigest()
            except OSError as exc:
                raise DatasetValidationError(f"Cannot verify artifact {name}: {exc}") from exc
            _check(actual_digest == expected_digest.lower(), f"artifact SHA-256 mismatch: {name}")
    arrays = {split: _load_split(directory, split, manifest) for split in SPLITS}
    ids: dict[str, tuple[str, str]] = {}
    numeric_rows: dict[str, tuple[tuple[float, ...], float, float]] = {}
    groups: dict[str, tuple[str, tuple[float, float]]] = {}
    fields: dict[tuple[float, float], tuple[str, str]] = {}
    features_seen: set[tuple[float, ...]] = set()
    group_betas: dict[str, list[float]] = {}
    group_counts = {}
    for split, batch in arrays.items():
        group_counts[split] = len(set(batch["group_id"].tolist()))
        for instance_id, group_id, feature, theta, teacher_time in zip(
            batch["id"].tolist(), batch["group_id"].tolist(), batch["features"],
            batch["theta"], batch["teacher_time"],
        ):
            triple = tuple(float(value) for value in feature)
            pair = triple[:2]
            _check(instance_id not in ids, f"duplicate instance ID across splits: {instance_id}")
            _check(triple not in features_seen, f"duplicate physical feature triple: {triple}")
            if group_id in groups:
                _check(groups[group_id][0] == split, f"group leakage across splits: {group_id}")
                _check(groups[group_id][1] == pair, f"group {group_id} contains different field pairs")
            if pair in fields:
                _check(fields[pair][0] == split, f"field-pair leakage across splits: {pair}")
                _check(fields[pair][1] == group_id, f"field pair {pair} is assigned multiple group IDs")
            ids[instance_id] = (split, group_id)
            numeric_rows[instance_id] = (triple, float(theta), float(teacher_time))
            groups[group_id] = (split, pair)
            fields[pair] = (split, group_id)
            features_seen.add(triple)
            group_betas.setdefault(group_id, []).append(triple[2])

    plan = manifest["config"].get("data", {})
    if "field_pairs" in plan and "beta_J_values" in plan:
        planned_groups, planned_betas = plan["field_pairs"], plan["beta_J_values"]
        _check(isinstance(planned_groups, dict) and set(planned_groups) == set(SPLITS),
               "config.data.field_pairs must specify all three splits")
        _check(all(type(count) is int and count > 0 for count in planned_groups.values()),
               "config.data.field_pairs must contain positive counts")
        _check(isinstance(planned_betas, list) and bool(planned_betas), "config.data.beta_J_values must be a nonempty list")
        _check(len(set(planned_betas)) == len(planned_betas), "config.data.beta_J_values must be distinct")
        for split in SPLITS:
            _check(group_counts[split] == planned_groups[split], f"{split}: group count differs from generation plan; possible skipped instances")
            _check(manifest["counts"][split] == planned_groups[split] * len(planned_betas),
                   f"{split}: count differs from generation plan; possible skipped instances")
        for group, betas in group_betas.items():
            _check(sorted(betas) == sorted(planned_betas), f"group {group}: missing or unexpected temperature values")

    records = {}
    try:
        lines = (directory / "instances.jsonl").read_text().splitlines()
    except OSError as exc:
        raise DatasetValidationError(f"Cannot read instances.jsonl: {exc}") from exc
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"instances.jsonl line {number}: invalid JSON") from exc
        _check(isinstance(record, dict) and {"id", "group_id", "split", "status"} <= record.keys(),
               f"instances.jsonl line {number}: missing index fields")
        _check(record["status"] == "accepted", f"instances.jsonl line {number}: non-accepted record or skipped instance")
        _check(all(isinstance(record[key], str) and record[key].strip() for key in ("id", "group_id", "split")),
               f"instances.jsonl line {number}: index fields must be nonempty strings")
        instance_id = record["id"]
        _check(instance_id not in records, f"instances.jsonl: duplicate ID {instance_id}")
        records[instance_id] = (record["split"], record["group_id"])
        numeric_fields = {"parameters", "theta_star", "t_star"}
        present_fields = numeric_fields.intersection(record)
        if present_fields:
            _check(present_fields == numeric_fields,
                   f"instances.jsonl line {number}: parameters, theta_star, and t_star must be supplied together")
            parameters = record["parameters"]
            _check(isinstance(parameters, dict) and set(parameters) == set(FEATURE_NAMES),
                   f"instances.jsonl line {number}: parameters must specify exactly {FEATURE_NAMES}")
            values = [parameters[name] for name in FEATURE_NAMES] + [record["theta_star"], record["t_star"]]
            _check(all(type(value) in (int, float) and np.isfinite(value) for value in values),
                   f"instances.jsonl line {number}: parameters and targets must be finite numeric scalars")
            _check(instance_id in numeric_rows,
                   f"instances.jsonl line {number}: numeric record ID is absent from split arrays")
            expected_features, expected_theta, expected_time = numeric_rows[instance_id]
            _check(tuple(float(value) for value in values[:3]) == expected_features,
                   f"instances.jsonl line {number}: numeric features do not match split arrays for {instance_id}")
            _check(float(record["theta_star"]) == expected_theta,
                   f"instances.jsonl line {number}: theta_star does not match split arrays for {instance_id}")
            _check(float(record["t_star"]) == expected_time,
                   f"instances.jsonl line {number}: t_star does not match split arrays for {instance_id}")
    _check(records == ids, "instances.jsonl records do not match split arrays exactly; missing, extra, or misassigned instances")
    rejected = directory / "rejected.jsonl"
    _check(not rejected.exists() or not rejected.read_text().strip(),
           "rejected.jsonl is nonempty: dataset generation has unresolved rejected instances")
    return {
        "passed": True, "schema_version": 1, "counts": dict(manifest["counts"]),
        "total_instances": len(ids), "group_counts": group_counts,
        "config_sha256": manifest["config_sha256"],
    }
