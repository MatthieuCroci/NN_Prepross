"""Strict, pickle-free data access for the n=4 edge/bulk Ry experiment.

Features are physical (hx/J, hz/J, beta*J); targets are (theta_edge,
theta_bulk).  Audits check numerical/schema integrity, never test performance.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from collections.abc import Mapping

import numpy as np


FEATURE_NAMES = ("hx_over_J", "hz_over_J", "beta_J")
TARGET_NAMES = ("theta_edge", "theta_bulk")
SPLITS = ("train", "validation", "test")
ARRAY_NAMES = frozenset(("features", "theta", "teacher_time", "shared_time", "id", "group_id"))


class DatasetValidationError(ValueError):
    """An archive, record or manifest violates the declared dataset contract."""


def _check(condition, message):
    if not condition:
        raise DatasetValidationError(message)


def canonical_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _bounds_array(bounds):
    _check(isinstance(bounds, Mapping) and set(bounds) == set(FEATURE_NAMES),
           "input_bounds must specify the three physical features exactly")
    try:
        raw = np.asarray([bounds[name] for name in FEATURE_NAMES])
        _check(raw.dtype.kind in "fiu", "input bounds must be real numeric pairs")
        values = raw.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise DatasetValidationError("input bounds must be real numeric pairs") from error
    _check(values.shape == (3, 2) and np.isfinite(values).all(), "input bounds must be finite (3,2) pairs")
    widths = values[:, 1] - values[:, 0]
    _check(np.isfinite(widths).all() and (widths > 0).all(), "input bound widths must be finite and positive")
    return values


def normalize_features(features, bounds):
    """Map fixed physical bounds to [-1,1], without fitting or clipping."""
    limits = _bounds_array(bounds)
    raw = np.asarray(features)
    _check(raw.dtype.kind in "fiu", "features must be real numeric values")
    values = raw.astype(np.float64)
    _check(values.ndim in (1, 2) and values.shape[-1] == 3,
           "features must have shape (3,) or (N,3)")
    _check(np.isfinite(values).all(), "features must be finite")
    _check(((values >= limits[:, 0]) & (values <= limits[:, 1])).all(),
           "features lie outside the physical input bounds")
    return 2 * (values - limits[:, 0]) / (limits[:, 1] - limits[:, 0]) - 1


def shared_time_from_record(record):
    """Extract the shared-angle reference; an optional scalar alias must agree."""
    reference = record.get("shared_angle_reference")
    _check(isinstance(reference, dict) and {"theta", "t_epsilon"} <= reference.keys(),
           "record requires shared_angle_reference.theta and .t_epsilon")
    angle, elapsed = reference["theta"], reference["t_epsilon"]
    _check(type(angle) in (int, float) and np.isfinite(angle), "shared reference angle must be finite")
    _check(type(elapsed) in (int, float) and np.isfinite(elapsed) and elapsed > 0,
           "shared reference time must be finite and positive")
    if "shared_time" in record:
        alias = record["shared_time"]
        _check(type(alias) in (int, float) and np.isfinite(alias) and float(alias) == float(elapsed),
               "shared_time alias disagrees with shared_angle_reference")
    return float(elapsed)


def _inside_path(directory, name, suffix=None):
    _check(isinstance(name, str) and bool(name), "artifact path must be a nonempty string")
    path = Path(name)
    _check(not path.is_absolute() and ".." not in path.parts,
           "artifact path must be relative and remain within the dataset")
    target = directory / path
    _check(target.resolve().is_relative_to(directory.resolve()), "artifact path escapes the dataset")
    if suffix is not None:
        _check(path.suffix == suffix, f"artifact must have suffix {suffix}")
    return target


def _read_manifest(directory, *, pending_allowed=False):
    try:
        manifest = json.loads((directory / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Cannot read manifest: {error}") from error
    required = {"schema_version", "status", "features", "targets", "counts", "splits",
                "config", "config_sha256", "source_fingerprints", "split_group_constraint"}
    _check(isinstance(manifest, dict) and required <= manifest.keys(), "manifest is missing required fields")
    _check(type(manifest["schema_version"]) is int and manifest["schema_version"] == 1,
           "unsupported manifest schema_version")
    statuses = ("ready", "generated_pending_audit") if pending_allowed else ("ready",)
    _check(manifest["status"] in statuses, f"manifest status must be one of {statuses}")
    _check(manifest["features"] == list(FEATURE_NAMES), "manifest feature order is incorrect")
    _check(manifest["targets"] == list(TARGET_NAMES), "manifest target order must be edge, bulk")
    for key in ("counts", "splits"):
        _check(isinstance(manifest[key], dict) and set(manifest[key]) == set(SPLITS),
               f"manifest {key} must specify exactly train/validation/test")
    _check(all(type(n) is int and n > 0 for n in manifest["counts"].values()),
           "manifest counts must be positive integers")
    _check(len(set(manifest["splits"].values())) == 3, "split paths must be distinct")
    for path in manifest["splits"].values():
        _inside_path(directory, path, ".npz")
    config = manifest["config"]
    _check(isinstance(config, dict), "manifest config must be an object")
    _bounds_array(config.get("input_bounds"))
    _check(config.get("physics", {}).get("training_n") == 4, "dataset must describe n=4")
    _check(config.get("control", {}).get("ansatz") == "edge_bulk_Ry_n4", "dataset requires edge_bulk_Ry_n4 controls")
    _check(_digest(manifest["config_sha256"]) and canonical_hash(config) == manifest["config_sha256"],
           "config_sha256 does not match the canonical configuration")
    sources = manifest["source_fingerprints"]
    _check(isinstance(sources, dict) and bool(sources), "source fingerprints must be a nonempty mapping")
    _check(all(isinstance(name, str) and name and _digest(digest) for name, digest in sources.items()),
           "source fingerprints must map source names to SHA-256 digests")
    _check(bool(manifest["split_group_constraint"]), "split grouping contract is missing")
    if manifest["status"] == "ready":
        _check("artifacts_sha256" in manifest, "ready data require artifact hashes")
    if "artifacts_sha256" in manifest:
        artifacts = manifest["artifacts_sha256"]
        _check(isinstance(artifacts, dict) and bool(artifacts), "artifact hashes must be a nonempty mapping")
        _check(set(manifest["splits"].values()) | {"instances.jsonl", "design.json"} <= artifacts.keys(),
               "artifact hashes must include split archives, instances.jsonl and design.json")
        for name, digest in artifacts.items():
            _inside_path(directory, name)
            _check(_digest(digest), "artifact hash must be a SHA-256 digest")
    return manifest


def _verify_artifact(directory, name, expected):
    try:
        actual = hashlib.sha256(_inside_path(directory, name).read_bytes()).hexdigest()
    except OSError as error:
        raise DatasetValidationError(f"Cannot read artifact {name}: {error}") from error
    _check(actual == expected, f"artifact SHA-256 mismatch: {name}")


def _load_split(directory, split, manifest):
    filename = manifest["splits"][split]
    if "artifacts_sha256" in manifest:
        _verify_artifact(directory, filename, manifest["artifacts_sha256"][filename])
    try:
        with np.load(directory / filename, allow_pickle=False) as archive:
            _check(set(archive.files) == ARRAY_NAMES, f"{split}: incorrect archive field set")
            arrays = {name: archive[name].copy() for name in ARRAY_NAMES}
    except (OSError, TypeError, ValueError) as error:
        raise DatasetValidationError(f"Cannot load {split} archive without pickle: {error}") from error
    count = manifest["counts"][split]
    for name, array in arrays.items():
        shape = (count, 3) if name == "features" else (count, 2) if name == "theta" else (count,)
        _check(array.shape == shape, f"{split}.{name}: expected shape {shape}, found {array.shape}")
        if name in ("id", "group_id"):
            _check(array.dtype.kind == "U" and all(value.strip() for value in array.tolist()),
                   f"{split}.{name}: require nonempty Unicode strings")
        else:
            _check(array.dtype == np.dtype("float64"), f"{split}.{name}: require float64")
            _check(np.isfinite(array).all(), f"{split}.{name}: values must be finite")
    _check(((arrays["theta"] >= -np.pi) & (arrays["theta"] < np.pi)).all(),
           f"{split}.theta must lie in [-pi,pi)")
    _check((arrays["teacher_time"] > 0).all() and (arrays["shared_time"] > 0).all(),
           f"{split}: teacher/reference times must be positive")
    normalize_features(arrays["features"], manifest["config"]["input_bounds"])
    _check(len(set(arrays["id"].tolist())) == count, f"{split}: duplicate instance IDs")
    return arrays


def load_split(dataset_dir, split):
    """Load one ready split in physical units; no simulation or performance scoring."""
    _check(split in SPLITS, "split must be train, validation or test")
    directory = Path(dataset_dir)
    return _load_split(directory, split, _read_manifest(directory))


def audit_dataset(dataset_dir):
    """Check artifact bytes, grouped design and exact label/record correspondence.

    Source fingerprints are provenance metadata: source files need not accompany
    a copied dataset. Generation/training can separately check their local bytes.
    A pending manifest may be audited before being marked ready by the generator.
    """
    directory = Path(dataset_dir)
    manifest = _read_manifest(directory, pending_allowed=True)
    for name, digest in manifest.get("artifacts_sha256", {}).items():
        _verify_artifact(directory, name, digest)
    rows, groups, fields, triples, group_betas, counts = {}, {}, {}, set(), {}, {}
    for split in SPLITS:
        arrays = _load_split(directory, split, manifest)
        counts[split] = len(set(arrays["group_id"].tolist()))
        for i, instance_id in enumerate(arrays["id"].tolist()):
            group = str(arrays["group_id"][i])
            feature = tuple(float(v) for v in arrays["features"][i])
            pair = feature[:2]
            _check(instance_id not in rows, f"duplicate instance ID: {instance_id}")
            _check(feature not in triples, f"duplicate physical feature triple: {feature}")
            if group in groups:
                _check(groups[group][0] == split, f"group leakage: {group}")
                _check(groups[group][1] == pair, f"group {group} contains different field pairs")
            if pair in fields:
                _check(fields[pair] == (split, group), f"field-pair leakage or multiple group IDs: {pair}")
            groups[group], fields[pair] = (split, pair), (split, group)
            triples.add(feature)
            group_betas.setdefault(group, []).append(feature[2])
            rows[instance_id] = (split, group, feature, tuple(arrays["theta"][i]),
                                 float(arrays["teacher_time"][i]), float(arrays["shared_time"][i]))
    plan = manifest["config"].get("data", {})
    expected_groups, betas = plan.get("field_pairs"), plan.get("beta_J_values")
    _check(isinstance(expected_groups, dict) and set(expected_groups) == set(SPLITS),
           "generation plan requires field-pair counts for all splits")
    _check(all(type(n) is int and n > 0 for n in expected_groups.values()), "invalid planned field-pair counts")
    _check(isinstance(betas, list) and betas and all(type(v) in (int, float) and np.isfinite(v) for v in betas),
           "generation plan requires finite temperature nodes")
    _check(len(set(betas)) == len(betas), "temperature nodes must be distinct")
    for split in SPLITS:
        _check(counts[split] == expected_groups[split], "group count differs from generation plan")
        _check(manifest["counts"][split] == expected_groups[split] * len(betas),
               "instance count differs from generation plan")
    for group, actual in group_betas.items():
        _check(sorted(actual) == sorted(betas), f"missing or unexpected temperature in group {group}")

    try:
        design = json.loads((directory / "design.json").read_text())
        records = [json.loads(line) for line in (directory / "instances.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Cannot read dataset records/design: {error}") from error
    _check(isinstance(design, list) and len(design) == len(rows), "design size does not match archives")
    _check(_digest(manifest.get("design_sha256")) and canonical_hash(design) == manifest["design_sha256"],
           "design_sha256 does not match frozen design")
    planned = {}
    for item in design:
        _check(isinstance(item, dict) and {"id", "group_id", "split", "parameters"} <= item.keys(),
               "design item is missing fields")
        _check(isinstance(item["id"], str) and item["id"] not in planned, "duplicate or invalid design ID")
        planned[item["id"]] = item
    _check(set(planned) == set(rows), "design IDs do not match archives")
    seen = set()
    required = {"id", "group_id", "split", "status", "parameters", "theta_star", "t_star",
                "shared_angle_reference", "config_sha256", "n", "epsilon"}
    for record in records:
        _check(isinstance(record, dict) and required <= record.keys(), "record missing required fields")
        identifier = record["id"]
        _check(isinstance(identifier, str) and identifier in rows and identifier not in seen,
               "record IDs are duplicate or absent from archives")
        _check(record["status"] == "accepted" and not record.get("rejection_reasons"),
               "non-accepted record cannot enter ready data")
        _check(record["config_sha256"] == manifest["config_sha256"], "record configuration hash mismatch")
        _check(record["n"] == 4 and record["epsilon"] == manifest["config"]["physics"]["trace_distance_epsilon"],
               "record size/tolerance differs from configuration")
        split, group, feature, theta, elapsed, shared = rows[identifier]
        _check(record["split"] == split and record["group_id"] == group, "record split/group mismatch")
        parameters = record["parameters"]
        _check(isinstance(parameters, dict) and set(parameters) == set(FEATURE_NAMES), "record parameters are invalid")
        values = [parameters[name] for name in FEATURE_NAMES]
        target = record["theta_star"]
        _check(isinstance(target, list) and len(target) == 2, "record theta_star must contain edge and bulk angles")
        _check(all(type(v) in (int, float) and np.isfinite(v) for v in values + target + [record["t_star"]]),
               "record features and targets must be finite numeric scalars")
        _check(tuple(values) == feature, "record features do not match archives")
        _check(tuple(target) == theta, "record theta_star does not match archives")
        _check(record["t_star"] == elapsed, "record t_star does not match archives")
        _check(shared_time_from_record(record) == shared, "record shared reference time does not match archives")
        _check(all(planned[identifier][key] == record[key] for key in ("id", "group_id", "split", "parameters")),
               "record does not match frozen design")
        seen.add(identifier)
    _check(seen == set(rows), "records do not match all archive rows")
    rejected = directory / "rejected.jsonl"
    _check(not rejected.exists() or not rejected.read_text().strip(), "unresolved rejected records remain")
    return {"passed": True, "schema_version": 1, "counts": dict(manifest["counts"]),
            "total_instances": len(rows), "group_counts": counts,
            "config_sha256": manifest["config_sha256"], "targets": list(TARGET_NAMES)}
