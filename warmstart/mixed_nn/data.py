"""Fresh mixed-size local caches with bounded loading and locked test physics.

Each Hamiltonian owns one packed float64 .npy file. Geometry supplies offsets
and shapes; readers expose readonly memory-map views without copying operators.
Only local dynamics/thermal patches are built, even for n=20. Optimizer labels
are finite-budget best-visited references, never certified global optima.
"""
from __future__ import annotations

import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from scipy.stats import qmc

from ..angle_study.benchmark import make_starts, optimize_run
from ..angle_study.objective import ProductAngleObjective
from ..krylov_patch.backend import DynamicsEvaluator, thermal_targets
from ..patch_nn.baselines import optimize_shared_angle
from ..patch_study.benchmark import canonical_hash, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/mixed_nn/data.py", "warmstart/angle_study/benchmark.py",
    "warmstart/angle_study/objective.py", "warmstart/krylov_patch/backend.py",
    "warmstart/krylov_patch/supplemental.py", "warmstart/patch_nn/baselines.py",
    "warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py",
    "warmstart/physics.py", "warmstart/teacher.py")
SIZES = [6, 8, 12, 16, 20]
SPLITS = {str(n): {"train": 64 if n <= 8 else 32, "validation": 8,
                   "test": 8 if n <= 8 else 16} for n in SIZES}
ARRAY_FIELDS = ("features", "teacher_angles", "teacher_reward", "field_reward",
                "shared_angles", "shared_reward", "target")


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def validate_config(config):
    if (config.get("schema_version") != 1 or config.get("sizes") != SIZES
            or config.get("splits") != SPLITS or config.get("seed") != 2026111317
            or config.get("beta") != .75 or config.get("J") != 1.
            or config.get("tau") != 4. or config.get("epsilon") != .01
            or config.get("dynamics_buffer") != 3 or config.get("thermal_buffer") != 4
            or config.get("rate_normalization") != "per_site_xyz_over_sqrt3"
            or config.get("field_reward_floor") != 1e-12
            or config.get("input_bounds") != {"hx": [.2, 1.], "hz_sites": [.1, .3]}
            or config["optimizer"]["max_evaluations"] != 250
            or config["optimizer"]["scale"] != 1e6):
        raise ValueError("Unsupported frozen mixed-size data protocol")


def feature_key(features):
    row = tuple(float(value) for value in features)
    return min(row, (row[0], *row[:0:-1]))


def make_design(config, prior_parameters=()):
    validate_config(config)
    forbidden = {feature_key([p["hx"], *p["hz_sites"]]) for p in prior_parameters
                 if len(p.get("hz_sites", [])) in config["sizes"]}
    design, seen = [], set()
    for n in config["sizes"]:
        counts = config["splits"][str(n)]
        total = sum(counts.values())
        fields = qmc.scale(qmc.LatinHypercube(n + 1, seed=config["seed"] + n).random(total),
                           [.2] + [.1] * n, [1.] + [.3] * n)
        order = np.random.default_rng(config["seed"] + 100 * n).permutation(total)
        offset = 0
        for split in ("train", "validation", "test"):
            for index, original in enumerate(order[offset:offset + counts[split]]):
                values = fields[original]
                key = feature_key(values)
                if key in forbidden or key in seen:
                    raise ArithmeticError("Fresh design collides with an existing/reflected Hamiltonian")
                seen.add(key)
                design.append({"id": f"{split}_n{n:02d}_h{index:03d}", "n": n, "split": split,
                    "features": values.tolist(), "seed": int(config["seed"] + 10000 * n + original),
                    "parameters": {"hx": float(values[0]), "hz_sites": values[1:].tolist(),
                                   "beta": config["beta"], "J": config["J"]}})
            offset += counts[split]
    return design


def prior_design_parameters(exclude):
    parameters, fingerprints = [], {}
    for top in ("results", "data", "datasets"):
        for path in sorted((ROOT / top).rglob("design.json")):
            if path.parent.resolve() == Path(exclude).resolve():
                continue
            data = json.loads(path.read_text())
            rows = data if isinstance(data, list) else data.get("instances", data.get("design", []))
            found = [row["parameters"] for row in rows if isinstance(row, dict)
                     and "parameters" in row and len(row["parameters"].get("hz_sites", [])) in SIZES]
            if found:
                parameters.extend(found)
                fingerprints[str(path.relative_to(ROOT))] = sha(path)
    return parameters, fingerprints


def build_record(entry, config):
    started = time.perf_counter()
    before = time.perf_counter()
    dynamics = DynamicsEvaluator(**entry["parameters"], buffer=3, tau=config["tau"],
                                 krylov_options=config["krylov"])
    dynamics_seconds = time.perf_counter() - before
    before = time.perf_counter()
    thermal = thermal_targets(**entry["parameters"], buffer=4, specs=dynamics.specs)
    thermal_seconds = time.perf_counter() - before
    objective = ProductAngleObjective(dynamics, thermal.target)
    dynamics_diagnostics, thermal_diagnostics = dynamics.diagnostics(), thermal.diagnostics()
    del dynamics, thermal
    if not dynamics_diagnostics["all_krylov_converged"]:
        raise ArithmeticError("Unconverged local Krylov computation")
    starts = make_starts(entry["parameters"], entry["seed"])
    runs = [optimize_run(objective, theta, config) for theta in starts["theta"]]
    winner = int(np.argmin([row["best_cost"] for row in runs]))
    theta = np.asarray(runs[winner]["best_theta"], dtype=np.float64)
    reward, field_reward = objective.value(theta), objective.value(starts["theta"][0])
    if reward > field_reward + 1e-12 + 1e-9 * abs(field_reward):
        raise ArithmeticError("Teacher lost its included field-aligned seed")
    shared = optimize_shared_angle(objective)
    geometry, offset = [], 0
    for group in objective.operator_groups:
        values = group["operators"]
        geometry.append({"interval": list(group["interval"]), "indices": group["indices"].tolist(),
                         "offset": offset, "shape": list(values.shape), "size": values.size})
        offset += values.size
    arrays = {"features": np.asarray(entry["features"], dtype=np.float64), "teacher_angles": theta,
              "teacher_reward": np.asarray(reward), "field_reward": np.asarray(field_reward),
              "shared_angles": np.asarray(shared["theta"]), "shared_reward": np.asarray(shared["cost"]),
              "target": objective.target}
    record = {**entry, "teacher_angles": theta.tolist(), "teacher_reward": reward,
              "field_reward": field_reward, "shared_angles": shared["theta"], "shared_reward": shared["cost"],
              "winner_run_index": winner, "teacher_runs": runs, "starts": {
                  "theta": starts["theta"].tolist(), "labels": starts["labels"].tolist(),
                  "metadata": starts["metadata"]}, "shared_angle": shared,
              "geometry": geometry, "geometry_sha256": canonical_hash(geometry),
              "operator_count": offset, "operator_payload_bytes": 8 * offset,
              "dynamics": dynamics_diagnostics, "thermal": thermal_diagnostics,
              "objective": objective.diagnostics(), "global_optimum_certified": False,
              "timings": {"dynamics_setup_seconds": dynamics_seconds, "thermal_setup_seconds": thermal_seconds,
                          "teacher_optimizer_seconds": sum(row["wall_seconds"] for row in runs),
                          "shared_optimizer_seconds": shared["wall_seconds"]},
              "wall_seconds": time.perf_counter() - started}
    return record, arrays, [group["operators"] for group in objective.operator_groups]


def _verify_files(folder, hashes):
    for relative, expected in hashes.items():
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha(path) != expected:
            raise ValueError(f"Artifact hash mismatch: {relative}")


def _verify_case(folder, entry, config_hash, fingerprints, verify_operators=True):
    case = folder / "cache" / entry["id"]
    manifest = json.loads((case / "case_manifest.json").read_text())
    if (manifest["status"] != "completed" or manifest["id"] != entry["id"]
            or manifest["config_sha256"] != config_hash or manifest["source_fingerprints"] != fingerprints
            or manifest["entry_sha256"] != canonical_hash(entry)):
        raise ValueError("Case identity/config/source provenance mismatch")
    expected_names = {"operators.npy", "values.npz", "record.json"}
    if set(manifest["artifacts_sha256"]) != expected_names:
        raise ValueError("Incomplete case artifact manifest")
    _verify_files(case, {name: value for name, value in manifest["artifacts_sha256"].items()
                         if verify_operators or name != "operators.npy"})
    record = json.loads((case / "record.json").read_text())
    if any(record[key] != value for key, value in entry.items()):
        raise ValueError("Case metadata differs from frozen design")
    if record["geometry_sha256"] != canonical_hash(record["geometry"]):
        raise ValueError("Geometry hash mismatch")
    return record, manifest


def _write_case(payload):
    folder_name, entry, config, fingerprints, config_hash = payload
    folder = Path(folder_name)
    if shutil.disk_usage(folder).free < config.get("minimum_free_disk_bytes", 4 * 2**30):
        raise OSError("Dataset generation stopped to preserve configured disk reserve")
    record, arrays, operators = build_record(entry, config)
    final = folder / "cache" / entry["id"]
    if final.exists():
        raise FileExistsError(f"Refusing to replace completed case {final}")
    before = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f".{entry['id']}.", dir=folder / "cache") as temporary:
        case = Path(temporary)
        packed = np.lib.format.open_memmap(case / "operators.npy", mode="w+", dtype=np.float64,
                                           shape=(record["operator_count"],))
        for values, geometry in zip(operators, record["geometry"]):
            packed[geometry["offset"]:geometry["offset"] + geometry["size"]] = values.reshape(-1)
        packed.flush()
        del packed
        np.savez(case / "values.npz", **arrays)
        record["config_sha256"] = config_hash
        record["timings"]["serialization_seconds"] = time.perf_counter() - before
        write_json(case / "record.json", record)
        write_json(case / "case_manifest.json", {"schema_version": 1, "status": "completed", "id": entry["id"],
            "config_sha256": config_hash, "entry_sha256": canonical_hash(entry),
            "source_fingerprints": fingerprints,
            "artifacts_sha256": {name: sha(case / name) for name in ("operators.npy", "values.npz", "record.json")}})
        case.rename(final)
    return entry["id"]


def _run_generation(folder, entries, config, fingerprints, config_hash, workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    pending = []
    for entry in entries:
        if (folder / "cache" / entry["id"]).exists():
            _verify_case(folder, entry, config_hash, fingerprints)
        else:
            pending.append(entry)
    payloads = [(str(folder), entry, config, fingerprints, config_hash) for entry in pending]
    completed = len(entries) - len(pending)
    if workers == 1:
        for payload in payloads:
            identifier = _write_case(payload)
            completed += 1
            if completed % 8 == 0 or completed == len(entries):
                print(f"Cached {completed}/{len(entries)} ({identifier})", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_write_case, payload) for payload in payloads]
            for future in as_completed(futures):
                identifier = future.result()
                completed += 1
                if completed % 8 == 0 or completed == len(entries):
                    print(f"Cached {completed}/{len(entries)} ({identifier})", flush=True)


def _metadata(record, arrays):
    return {**{key: record[key] for key in ("id", "n", "split", "parameters", "seed")},
            **{key: arrays[key].tolist() for key in ARRAY_FIELDS if key != "target"}}


def _assemble(folder, design, split, config_hash, fingerprints):
    rows = []
    for entry in design:
        if entry["split"] != split:
            continue
        record, _ = _verify_case(folder, entry, config_hash, fingerprints, verify_operators=False)
        with np.load(folder / "cache" / entry["id"] / "values.npz", allow_pickle=False) as values:
            rows.append(_metadata(record, values))
    write_json(folder / f"{split}.json", rows)


def _artifacts(folder, entries, split_names, include_design=False):
    names = [f"{split}.json" for split in split_names]
    if include_design:
        names += ["config.json", "design.json"]
    hashes = {name: sha(folder / name) for name in names}
    for entry in entries:
        prefix = f"cache/{entry['id']}"
        path = folder / prefix / "case_manifest.json"
        case = json.loads(path.read_text())
        hashes[f"{prefix}/case_manifest.json"] = sha(path)
        hashes.update({f"{prefix}/{name}": value for name, value in case["artifacts_sha256"].items()})
    return hashes


def _base_context(folder, require_ready=True):
    manifest = json.loads((folder / "manifest.json").read_text())
    if require_ready and manifest["status"] != "train_validation_ready":
        raise ValueError("Training/validation data are not ready")
    config = json.loads((folder / "config.json").read_text())
    design = json.loads((folder / "design.json").read_text())
    validate_config(config)
    if (canonical_hash(config) != manifest["config_sha256"]
            or canonical_hash(design) != manifest["design_sha256"]
            or source_hashes() != manifest["source_fingerprints"]):
        raise ValueError("Frozen data configuration/design/source changed")
    for relative, expected in manifest["prior_design_fingerprints"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError("Prior design changed after exclusion audit")
    return manifest, config, design


def generate(config_path, workers=2, resume=False):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    validate_config(config)
    folder = (ROOT / config["dataset_directory"]).resolve()
    config_hash, fingerprints = canonical_hash(config), source_hashes()
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise FileExistsError(f"Refusing nonempty dataset {folder}")
        manifest, stored, design = _base_context(folder, require_ready=False)
        if stored != config or manifest["source_fingerprints"] != fingerprints:
            raise ValueError("Resume protocol differs from frozen data generation")
        if manifest["status"] == "train_validation_ready":
            audit_dataset(folder)
            return manifest
    else:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cache").mkdir()
        prior, prior_sources = prior_design_parameters(folder)
        design = make_design(config, prior)
        write_json(folder / "config.json", config)
        write_json(folder / "design.json", design)
        manifest = {"schema_version": 1, "status": "generating", "config_sha256": config_hash,
            "design_sha256": canonical_hash(design), "source_fingerprints": fingerprints,
            "prior_design_fingerprints": prior_sources, "prior_parameters_checked": len(prior),
            "test_physics_generated": False, "test_performance_evaluated": False,
            "cache_format": "one packed readonly float64 npy per Hamiltonian; geometry offset/shape views",
            "global_optimum_certified": False}
        write_json(folder / "manifest.json", manifest)
    entries = [row for row in design if row["split"] != "test"]
    started = time.perf_counter()
    _run_generation(folder, entries, config, fingerprints, config_hash, workers)
    for split in ("train", "validation"):
        _assemble(folder, design, split, config_hash, fingerprints)
    if source_hashes() != fingerprints or canonical_hash(json.loads(config_path.read_text())) != config_hash:
        raise RuntimeError("Frozen configuration/source changed during generation")
    manifest.update(status="train_validation_ready", record_count=len(entries),
        generation_seconds_this_invocation=time.perf_counter() - started,
        artifacts_sha256=_artifacts(folder, entries, ("train", "validation"), True))
    write_json(folder / "manifest.json", manifest)
    return manifest


def validate_frozen_selection(folder, selection_path):
    folder, selection_path = Path(folder), Path(selection_path)
    frozen = json.loads(selection_path.read_text())
    required = ("checkpoint_path", "checkpoint_sha256", "rbf_choice", "rbf_choice_sha256",
                "config_sha256", "training_manifest_sha256")
    if (frozen.get("schema_version") != 1 or frozen.get("status") != "choices_frozen"
            or frozen.get("choices_frozen_before_test") is not True or not all(key in frozen for key in required)):
        raise PermissionError("Checkpoint and fixed same-size RBF policy must be frozen before test physics")
    base, config, design = _base_context(folder)
    if (sha(Path(frozen["checkpoint_path"])) != frozen["checkpoint_sha256"]
            or frozen["rbf_choice"] != config["interpolation"]
            or canonical_hash(frozen["rbf_choice"]) != frozen["rbf_choice_sha256"]
            or frozen["config_sha256"] != base["config_sha256"]
            or frozen["training_manifest_sha256"] != sha(folder / "manifest.json")):
        raise ValueError("Frozen checkpoint/RBF/config/training-data hashes do not match")
    return frozen, base, config, design


def generate_test(dataset_dir, selection_path, workers=2, resume=False):
    folder, selection_path = Path(dataset_dir).resolve(), Path(selection_path).resolve()
    _, base, config, design = validate_frozen_selection(folder, selection_path)
    selection_hash, training_hash = sha(selection_path), sha(folder / "manifest.json")
    path = folder / "test_manifest.json"
    if path.exists():
        if not resume:
            raise FileExistsError("Test generation already started/completed")
        manifest = json.loads(path.read_text())
        if (manifest["frozen_selection_sha256"] != selection_hash
                or manifest["training_manifest_sha256"] != training_hash):
            raise ValueError("Resumed test generation has different frozen choices")
        if manifest["status"] == "test_data_ready":
            audit_dataset(folder, include_test=True)
            return manifest
    else:
        manifest = {"schema_version": 1, "status": "generating", "frozen_selection_path": str(selection_path),
            "frozen_selection_sha256": selection_hash, "training_manifest_sha256": training_hash,
            "config_sha256": base["config_sha256"], "source_fingerprints": base["source_fingerprints"],
            "test_performance_evaluated": False}
        write_json(path, manifest)
    entries = [row for row in design if row["split"] == "test"]
    started = time.perf_counter()
    _run_generation(folder, entries, config, base["source_fingerprints"], base["config_sha256"], workers)
    _assemble(folder, design, "test", base["config_sha256"], base["source_fingerprints"])
    validate_frozen_selection(folder, selection_path)
    if sha(selection_path) != selection_hash or sha(folder / "manifest.json") != training_hash:
        raise RuntimeError("Frozen selection/training manifest changed during test generation")
    manifest.update(status="test_data_ready", record_count=len(entries),
        generation_seconds_this_invocation=time.perf_counter() - started,
        artifacts_sha256=_artifacts(folder, entries, ("test",)))
    write_json(path, manifest)
    return manifest


def _split_manifest(folder, split, base):
    if split in ("train", "validation"):
        return base
    if split != "test":
        raise ValueError("Unknown split")
    path = folder / "test_manifest.json"
    if not path.exists():
        raise PermissionError("Test cache remains locked")
    manifest = json.loads(path.read_text())
    if manifest["status"] != "test_data_ready":
        raise PermissionError("Test data are not ready")
    validate_frozen_selection(folder, manifest["frozen_selection_path"])
    if (manifest["training_manifest_sha256"] != sha(folder / "manifest.json")
            or manifest["frozen_selection_sha256"] != sha(manifest["frozen_selection_path"])
            or manifest["source_fingerprints"] != base["source_fingerprints"]):
        raise ValueError("Test data no longer bind the frozen choices")
    return manifest


def _read_values(folder, entry, base, manifest):
    prefix = f"cache/{entry['id']}"
    required = [f"{prefix}/{name}" for name in ("case_manifest.json", "record.json", "values.npz")]
    if any(name not in manifest["artifacts_sha256"] for name in required):
        raise ValueError("Case absent from dataset artifact manifest")
    _verify_files(folder, {name: manifest["artifacts_sha256"][name] for name in required})
    record, case_manifest = _verify_case(folder, entry, base["config_sha256"], base["source_fingerprints"], False)
    with np.load(folder / prefix / "values.npz", allow_pickle=False) as source:
        if set(source.files) != set(ARRAY_FIELDS):
            raise ValueError("Invalid cache metadata arrays")
        arrays = {name: source[name].copy() for name in source.files}
    n = entry["n"]
    for name in ARRAY_FIELDS:
        expected = (n + 1,) if name == "features" else ((n,) if name.endswith("angles") else
                   ((12 * n - 9,) if name == "target" else ()))
        if arrays[name].shape != expected or arrays[name].dtype != np.float64 or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Invalid shape/dtype/value for {name}")
        if name != "target" and not np.array_equal(arrays[name], np.asarray(record[name])):
            raise ValueError("Array metadata differs from case record")
    if min(float(arrays[name]) for name in ("field_reward", "teacher_reward", "shared_reward")) < 0:
        raise ValueError("Squared costs must be nonnegative")
    return record, arrays, case_manifest


def load_split(dataset_dir, split, n=None):
    """Return lightweight per-H dictionaries; never load operator payloads."""
    folder = Path(dataset_dir).resolve()
    base, _, design = _base_context(folder)
    manifest = _split_manifest(folder, split, base)
    filename = f"{split}.json"
    if filename not in manifest["artifacts_sha256"]:
        raise ValueError("Missing assembled split hash")
    _verify_files(folder, {filename: manifest["artifacts_sha256"][filename]})
    rows = json.loads((folder / filename).read_text())
    entries = [entry for entry in design if entry["split"] == split]
    if len(rows) != len(entries):
        raise ValueError("Assembled split length differs from design")
    for row, entry in zip(rows, entries):
        record, arrays, _ = _read_values(folder, entry, base, manifest)
        if row != _metadata(record, arrays):
            raise ValueError("Assembled split differs from frozen case metadata")
    return [row for row in rows if n is None or row["n"] == n]


def audit_dataset(dataset_dir, verify_cache_hashes=True, include_test=False):
    folder = Path(dataset_dir).resolve()
    base, config, design = _base_context(folder)
    # Replay the exclusions actually frozen before generation. Later result
    # directories may legitimately contain copies of this same design.
    prior = []
    for relative in base["prior_design_fingerprints"]:
        contents = json.loads((ROOT / relative).read_text())
        rows = contents if isinstance(contents, list) else contents.get("instances", contents.get("design", []))
        prior.extend(row["parameters"] for row in rows if isinstance(row, dict) and "parameters" in row
                     and len(row["parameters"].get("hz_sites", [])) in SIZES)
    if make_design(config, prior) != design:
        raise ValueError("Dataset design is not the declared fresh/reflection-disjoint design")
    manifests = [base]
    splits = ["train", "validation"]
    if include_test:
        manifests.append(_split_manifest(folder, "test", base))
        splits.append("test")
    checked = 0
    for manifest in manifests:
        hashes = {name: value for name, value in manifest["artifacts_sha256"].items()
                  if verify_cache_hashes or not name.endswith("/operators.npy")}
        _verify_files(folder, hashes)
        checked += len(hashes)
    counts = {split: len(load_split(folder, split)) for split in splits}
    if not include_test and not (folder / "test_manifest.json").exists():
        if any((folder / "cache" / row["id"]).exists() for row in design if row["split"] == "test"):
            raise ValueError("Test physics appeared before frozen choices")
    return {"valid": True, "counts": counts, "artifact_hashes_checked": checked,
            "full_operator_hashes_checked": bool(verify_cache_hashes), "test_included": include_test}


class CaseStore:
    """Bounded LRU of readonly mapped cases; no full-cache tensor batches.

    The budget counts logical operator payload. OS page cache/RSS can differ.
    Eviction drops store references; it never invalidates a view still in use.
    Hash each operator file once, then reject inode/size/mtime changes on reopen.
    """
    def __init__(self, dataset_dir, cache_bytes=512 * 2**20, allow_test=False):
        if type(cache_bytes) is not int or cache_bytes < 1:
            raise ValueError("cache_bytes must be a positive integer")
        self.folder = Path(dataset_dir).resolve()
        self.base, self.config, design = _base_context(self.folder)
        self.entries = {row["id"]: row for row in design}
        self.allow_test = bool(allow_test)
        self.manifests = {"train": self.base, "validation": self.base}
        if self.allow_test:
            self.manifests["test"] = _split_manifest(self.folder, "test", self.base)
        self.cache_bytes, self.cached_bytes, self.cache = cache_bytes, 0, OrderedDict()
        self.verified_signatures = {}
        self.metadata_cache = {}
        self.hits = self.misses = self.evictions = self.opens = 0
        self.metadata_reads = 0
        self.hash_seconds = self.load_seconds = self.metadata_load_seconds = 0.

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return (stat.st_ino, stat.st_size, stat.st_mtime_ns)

    def _case_metadata(self, identifier, entry, manifest):
        directory = self.folder / "cache" / identifier
        names = ("record.json", "values.npz", "case_manifest.json")
        signatures = {name: self._signature(directory / name) for name in names}
        if identifier in self.metadata_cache:
            record, arrays, case_manifest, old_signatures = self.metadata_cache[identifier]
            if signatures != old_signatures:
                raise ValueError("Case metadata changed after verification")
            return record, arrays, case_manifest
        before = time.perf_counter()
        record, arrays, case_manifest = _read_values(self.folder, entry, self.base, manifest)
        # Histories remain in the hash-bound record on disk. Training needs only
        # labels/diagnostics, so avoid retaining hundreds of Python angle lists.
        if "teacher_runs" in record:
            record["teacher_history_sha256"] = [canonical_hash(run.get("history", []))
                                                 for run in record["teacher_runs"]]
            record["teacher_runs"] = [{key: value for key, value in run.items() if key != "history"}
                                      for run in record["teacher_runs"]]
            record["teacher_histories_in_memory"] = False
        for values in arrays.values():
            values.flags.writeable = False
        self.metadata_cache[identifier] = (record, arrays, case_manifest, signatures)
        self.metadata_reads += 1
        self.metadata_load_seconds += time.perf_counter() - before
        return record, arrays, case_manifest

    def get_case(self, identifier):
        if identifier not in self.entries:
            raise KeyError(identifier)
        entry = self.entries[identifier]
        if entry["split"] == "test" and not self.allow_test:
            raise PermissionError("Test cases are not available to this store")
        if identifier in self.cache:
            self.hits += 1
            self.cache.move_to_end(identifier)
            return self.cache[identifier]
        self.misses += 1
        started = time.perf_counter()
        manifest = self.manifests[entry["split"]]
        record, arrays, case_manifest = self._case_metadata(identifier, entry, manifest)
        relative = f"cache/{identifier}/operators.npy"
        path = self.folder / relative
        expected = manifest["artifacts_sha256"].get(relative)
        if expected != case_manifest["artifacts_sha256"]["operators.npy"]:
            raise ValueError("Packed cache hash differs between manifests")
        signature = self._signature(path)
        if identifier in self.verified_signatures:
            if signature != self.verified_signatures[identifier]:
                raise ValueError("Packed cache changed after verification")
        else:
            before = time.perf_counter()
            if sha(path) != expected:
                raise ValueError("Packed operator cache hash mismatch")
            self.hash_seconds += time.perf_counter() - before
            self.verified_signatures[identifier] = signature
        packed = np.load(path, mmap_mode="r", allow_pickle=False)
        if packed.dtype != np.float64 or packed.shape != (record["operator_count"],):
            raise ValueError("Invalid packed cache dtype/size")
        operators, seen, offset = [], [], 0
        for group in record["geometry"]:
            first, last = group["interval"]
            indices, shape = group["indices"], tuple(group["shape"])
            expected_shape = (len(indices), 2 ** (last - first + 1), 2 ** (last - first + 1))
            if (not 0 <= first <= last < entry["n"] or shape != expected_shape
                    or group["offset"] != offset or group["size"] != int(np.prod(shape))):
                raise ValueError("Invalid packed geometry")
            operators.append(packed[offset:offset + group["size"]].reshape(shape))
            seen.extend(indices)
            offset += group["size"]
        if offset != len(packed) or sorted(seen) != list(range(len(arrays["target"]))):
            raise ValueError("Packed geometry does not cover arrays/observables exactly")
        payload = packed.nbytes
        case = {**entry, **arrays, "field_reward": float(arrays["field_reward"]),
                "teacher_reward": float(arrays["teacher_reward"]), "shared_reward": float(arrays["shared_reward"]),
                "operators": operators, "geometry": record["geometry"], "record": record,
                "record_path": str(self.folder / "cache" / identifier / "record.json"),
                "operator_payload_bytes": payload}
        self.opens += 1
        while self.cache and self.cached_bytes + payload > self.cache_bytes:
            _, evicted = self.cache.popitem(last=False)
            self.cached_bytes -= evicted["operator_payload_bytes"]
            self.evictions += 1
        if payload <= self.cache_bytes:
            self.cache[identifier] = case
            self.cached_bytes += payload
        self.load_seconds += time.perf_counter() - started
        return case

    def diagnostics(self):
        return {"cache_budget_bytes": self.cache_bytes, "cached_operator_bytes": self.cached_bytes,
                "cached_cases": len(self.cache), "hits": self.hits, "misses": self.misses,
                "opens": self.opens, "evictions": self.evictions, "hash_seconds": self.hash_seconds,
                "metadata_reads": self.metadata_reads, "metadata_cached_cases": len(self.metadata_cache),
                "metadata_load_seconds": self.metadata_load_seconds,
                "load_seconds": self.load_seconds, "allow_test": self.allow_test,
                "memory_scope": "LRU budget counts mapped operators, not compact metadata, RSS/OS page cache, or caller-held views"}

    def close(self):
        self.cache.clear()
        self.cached_bytes = 0
        self.metadata_cache.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/mixed_nn_v1.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--test-selection")
    args = parser.parse_args()
    if args.test_selection:
        configuration = json.loads(Path(args.config).read_text())
        generate_test(ROOT / configuration["dataset_directory"], args.test_selection, args.workers, args.resume)
    else:
        generate(args.config, args.workers, args.resume)
