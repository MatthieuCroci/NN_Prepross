"""Frozen fresh-Hamiltonian caches and assisted labels; test physics is locked."""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import qmc
from ..angle_study.benchmark import make_starts, optimize_run
from ..angle_study.objective import ProductAngleObjective
from ..krylov_patch.backend import DynamicsEvaluator, thermal_targets
from ..patch_study.benchmark import canonical_hash, sha, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ("warmstart/patch_nn/data.py", "warmstart/angle_study/benchmark.py", "warmstart/angle_study/objective.py",
                "warmstart/krylov_patch/backend.py", "warmstart/krylov_patch/supplemental.py",
                "warmstart/patch_study/benchmark.py", "warmstart/patch_study/backend.py", "warmstart/physics.py", "warmstart/teacher.py")


def source_hashes():
    return {name: sha(ROOT / name) for name in SOURCE_NAMES}


def validate_config(config):
    if (config["schema_version"] != 1 or config["n"] != 6 or config["beta"] != .75 or config["J"] != 1.
            or config["tau"] != 4. or config["epsilon"] != .01
            or config["splits"] != {"train": 512, "validation": 64, "test": 64}
            or config["dynamics_buffer"] != 3 or config["thermal_buffer"] != 4
            or config["field_reward_floor"] != 1e-12):
        raise ValueError("Unsupported fixed n6 NN dataset protocol")


def feature_key(features):
    row = tuple(float(value) for value in features)
    return min(row, (row[0], *row[:0:-1]))


def make_design(config, prior_parameters=()):
    validate_config(config)
    forbidden = {feature_key([p["hx"], *p["hz_sites"]]) for p in prior_parameters if len(p.get("hz_sites", [])) == 6}
    lower = [config["input_bounds"]["hx"][0]] + [config["input_bounds"]["hz_sites"][0]] * 6
    upper = [config["input_bounds"]["hx"][1]] + [config["input_bounds"]["hz_sites"][1]] * 6
    fields = qmc.scale(qmc.LatinHypercube(7, seed=config["seed"]).random(640), lower, upper)
    order = np.random.default_rng(config["seed"] + 1).permutation(640)
    design, seen, offset = [], set(), 0
    for split, count in config["splits"].items():
        for index, original in enumerate(order[offset:offset + count]):
            values = fields[original]
            key = feature_key(values)
            if key in forbidden or key in seen:
                raise ArithmeticError("Fresh design collides with an existing/reflected Hamiltonian")
            seen.add(key)
            design.append({"id": f"{split}_h{index:03d}", "split": split, "features": values.tolist(),
                           "seed": int(config["seed"] + 1000 + original),
                           "parameters": {"hx": float(values[0]), "hz_sites": values[1:].tolist(), "beta": config["beta"]}})
        offset += count
    return design


def prior_design_parameters(exclude):
    parameters, sources = [], {}
    for name in ("results", "data", "datasets"):
        base = ROOT / name
        if not base.exists():
            continue
        for path in sorted(base.rglob("design.json")):
            if path.parent.resolve() == Path(exclude).resolve():
                continue
            data = json.loads(path.read_text())
            rows = data if isinstance(data, list) else data.get("instances", data.get("design", []))
            found = [row["parameters"] for row in rows if isinstance(row, dict) and "parameters" in row
                     and len(row["parameters"].get("hz_sites", [])) == 6]
            if found:
                parameters.extend(found); sources[str(path.relative_to(ROOT))] = sha(path)
    return parameters, sources


def build_record(entry, config):
    """No global generator/spectrum: local evolved operators and patch reward."""
    started = time.perf_counter()
    dynamics = DynamicsEvaluator(**entry["parameters"], buffer=3, tau=config["tau"], krylov_options=config["krylov"])
    thermal = thermal_targets(**entry["parameters"], buffer=4)
    objective = ProductAngleObjective(dynamics, thermal.target)
    starts = make_starts(entry["parameters"], entry["seed"])
    runs = [optimize_run(objective, theta, config) for theta in starts["theta"]]
    winner = int(np.argmin([run["best_cost"] for run in runs]))
    theta = np.asarray(runs[winner]["best_theta"], float)
    teacher_reward = objective.value(theta)
    field_reward = objective.value(starts["theta"][0])
    if teacher_reward > field_reward + 1e-12 + 1e-9 * abs(field_reward):
        raise ArithmeticError("Best-visited teacher lost its included field-aligned seed")
    geometry = [{"interval": list(group["interval"]), "indices": group["indices"].tolist()} for group in objective.operator_groups]
    arrays = {"features": np.asarray(entry["features"]), "teacher_angles": theta, "target": thermal.target.copy(),
              "teacher_reward": np.asarray(teacher_reward), "field_reward": np.asarray(field_reward)}
    for index, group in enumerate(objective.operator_groups):
        arrays[f"op_{index}"] = np.asarray(group["operators"], dtype=np.float64)
    record = {**entry, "winner_run_index": winner, "teacher_angles": theta.tolist(),
              "teacher_reward": teacher_reward, "field_reward": field_reward,
              "teacher_runs": [{key: value for key, value in run.items() if key != "history"} for run in runs],
              "teacher_history_sha256": [canonical_hash(run["history"]) for run in runs],
              "geometry_sha256": canonical_hash(geometry), "dynamics": dynamics.diagnostics(),
              "thermal": thermal.diagnostics(), "objective": objective.diagnostics(),
              "global_optimum_certified": False, "wall_seconds": time.perf_counter() - started}
    return record, arrays, geometry


def _worker(payload):
    return build_record(*payload)


def _write_record(folder, record, arrays, geometry, config_hash):
    geometry_path = folder / "geometry.json"
    if geometry_path.exists():
        if canonical_hash(json.loads(geometry_path.read_text())) != canonical_hash(geometry):
            raise ArithmeticError("Cache geometry changed across Hamiltonians")
    else:
        write_json(geometry_path, geometry)
    record["config_sha256"] = config_hash
    np.savez_compressed(folder / "cache" / f"{record['id']}.npz", **arrays)
    write_json(folder / "cache" / f"{record['id']}.json", record)


def _assemble_split(folder, design, split):
    entries = [row for row in design if row["split"] == split]
    values = {key: [] for key in ("features", "teacher_angles", "target", "teacher_reward", "field_reward")}
    for entry in entries:
        with np.load(folder / "cache" / f"{entry['id']}.npz", allow_pickle=False) as cache:
            for key in values:
                values[key].append(cache[key].copy())
    np.savez_compressed(folder / f"{split}.npz", ids=np.asarray([row["id"] for row in entries]),
                        **{key: np.asarray(value) for key, value in values.items()})


def generate(config_path, workers=1, resume=False):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text()); validate_config(config)
    folder = ROOT / config["dataset_directory"]
    fingerprints, config_hash = source_hashes(), canonical_hash(config)
    if folder.exists() and any(folder.iterdir()):
        if not resume:
            raise FileExistsError(f"Refusing nonempty dataset {folder}")
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["config_sha256"] != config_hash or manifest["source_fingerprints"] != fingerprints:
            raise ValueError("Resume config/source fingerprints changed")
        if manifest["status"] == "train_validation_ready":
            return manifest
        design = json.loads((folder / "design.json").read_text())
    else:
        folder.mkdir(parents=True, exist_ok=True); (folder / "cache").mkdir()
        prior, prior_sources = prior_design_parameters(folder)
        design = make_design(config, prior)
        write_json(folder / "config.json", config); write_json(folder / "design.json", design)
        manifest = {"schema_version": 1, "status": "generating", "config_sha256": config_hash,
                    "design_sha256": canonical_hash(design), "source_fingerprints": fingerprints,
                    "prior_design_fingerprints": prior_sources, "prior_n6_parameters_checked": len(prior),
                    "test_physics_generated": False, "test_performance_evaluated": False}
        write_json(folder / "manifest.json", manifest)
    entries = [row for row in design if row["split"] != "test"]
    pending = []
    for row in entries:
        cache, metadata = folder / "cache" / f"{row['id']}.npz", folder / "cache" / f"{row['id']}.json"
        if cache.exists() and metadata.exists():
            old = json.loads(metadata.read_text())
            if old["id"] != row["id"] or old["config_sha256"] != config_hash or old["features"] != row["features"]:
                raise ValueError("Resume cache identity/config mismatch")
        else:
            pending.append(row)
    started = time.perf_counter()
    if workers < 1:
        raise ValueError("workers must be positive")
    iterator = map(_worker, [(row, config) for row in pending]) if workers == 1 else None
    executor = None
    if workers > 1:
        executor = ProcessPoolExecutor(max_workers=workers)
        iterator = executor.map(_worker, [(row, config) for row in pending], chunksize=1)
    try:
        for index, (record, arrays, geometry) in enumerate(iterator, 1):
            _write_record(folder, record, arrays, geometry, config_hash)
            if index % 8 == 0 or index == len(pending):
                print(f"Cached {len(entries)-len(pending)+index}/{len(entries)} train/validation Hamiltonians", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    for split in ("train", "validation"):
        _assemble_split(folder, design, split)
    if source_hashes() != fingerprints or canonical_hash(json.loads(config_path.read_text())) != config_hash:
        raise RuntimeError("Frozen data source/config changed during generation")
    manifest.update(status="train_validation_ready", record_count=len(entries), wall_seconds=time.perf_counter()-started,
                    artifacts_sha256={str(path.relative_to(folder)): sha(path) for path in sorted(folder.rglob("*"))
                                      if path.is_file() and path.name != "manifest.json"})
    write_json(folder / "manifest.json", manifest)
    return manifest


def load_split(dataset_dir, split):
    folder = Path(dataset_dir)
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown split")
    name = "test_manifest.json" if split == "test" else "manifest.json"
    if not (folder / name).exists():
        raise PermissionError("Test caches remain locked until final choices are frozen")
    manifest = json.loads((folder / name).read_text())
    expected = "test_data_ready" if split == "test" else "train_validation_ready"
    if manifest["status"] != expected:
        raise ValueError("Requested split is not ready")
    if split == "test":
        if (sha(folder / "manifest.json") != manifest["training_manifest_sha256"]
                or sha(manifest["frozen_selection_path"]) != manifest["frozen_selection_sha256"]):
            raise ValueError("Final-test data no longer matches its frozen selection/training manifest")
    hashes = manifest["artifacts_sha256"]
    def verify(relative):
        path = folder / relative
        if relative not in hashes or sha(path) != hashes[relative]:
            raise ValueError(f"Dataset artifact hash mismatch: {relative}")
        return path
    geometry = json.loads(verify("geometry.json").read_text())
    with np.load(verify(f"{split}.npz"), allow_pickle=False) as payload:
        data = {key: payload[key].copy() for key in payload.files}
    if data["features"].shape != (len(data["ids"]), 7) or data["teacher_angles"].shape != (len(data["ids"]), 6):
        raise ValueError("Invalid cache feature/label shapes")
    operators = [[] for _ in geometry]
    for index, identifier in enumerate(data["ids"].tolist()):
        record = json.loads(verify(f"cache/{identifier}.json").read_text())
        if record["id"] != identifier or record["split"] != split or record["geometry_sha256"] != canonical_hash(geometry):
            raise ValueError("Cache ID/split/geometry mismatch")
        for key in ("features", "teacher_angles", "teacher_reward", "field_reward"):
            if not np.array_equal(np.asarray(record[key]), data[key][index]):
                raise ValueError("Cache metadata differs from assembled labels/features")
        with np.load(verify(f"cache/{identifier}.npz"), allow_pickle=False) as payload:
            for key in ("features", "teacher_angles", "target", "teacher_reward", "field_reward"):
                if not np.array_equal(payload[key], data[key][index]):
                    raise ValueError("Assembled split differs from per-H cache")
            for group in range(len(geometry)):
                operator = payload[f"op_{group}"].copy()
                sites = geometry[group]["interval"][1] - geometry[group]["interval"][0] + 1
                if operator.shape != (len(geometry[group]["indices"]), 2 ** sites, 2 ** sites) or not np.isfinite(operator).all():
                    raise ValueError("Invalid operator cache shape/values")
                operators[group].append(operator)
    data.update(operators=[np.asarray(values) for values in operators], geometry=geometry)
    if not all(np.isfinite(data[key]).all() for key in ("features", "teacher_angles", "target", "teacher_reward", "field_reward")):
        raise ValueError("Nonfinite cache data")
    return data


def generate_test(dataset_dir, selection_path):
    """Final-stage only: preserve the immutable training manifest and labels."""
    folder, selection_path = Path(dataset_dir), Path(selection_path)
    frozen = json.loads(selection_path.read_text())
    if (frozen.get("schema_version") != 1 or frozen.get("status") != "choices_frozen"
            or not frozen.get("choices_frozen_before_test")
            or not all(key in frozen for key in ("checkpoint_path", "checkpoint_sha256", "rbf_choice", "rbf_choice_sha256",
                                                 "config_sha256", "training_manifest_sha256"))):
        raise PermissionError("Final checkpoint and interpolation choices must be frozen before test generation")
    base = json.loads((folder / "manifest.json").read_text())
    if base["status"] != "train_validation_ready" or source_hashes() != base["source_fingerprints"]:
        raise ValueError("Frozen training data/source not ready")
    if (sha(frozen["checkpoint_path"]) != frozen["checkpoint_sha256"]
            or canonical_hash(frozen["rbf_choice"]) != frozen["rbf_choice_sha256"]
            or frozen["config_sha256"] != base["config_sha256"]
            or frozen["training_manifest_sha256"] != sha(folder / "manifest.json")):
        raise ValueError("Final checkpoint/baseline/config/dataset hashes do not match frozen choices")
    if (folder / "test_manifest.json").exists() or (folder / "test.npz").exists():
        raise FileExistsError("Test generation already started/completed")
    config = json.loads((folder / "config.json").read_text())
    design = json.loads((folder / "design.json").read_text())
    selection_hash = sha(selection_path)
    if canonical_hash(config) != base["config_sha256"] or canonical_hash(design) != base["design_sha256"]:
        raise ValueError("Stored configuration/design differs from the frozen data protocol")
    entries = [row for row in design if row["split"] == "test"]
    for index, entry in enumerate(entries, 1):
        record, arrays, geometry = build_record(entry, config)
        _write_record(folder, record, arrays, geometry, base["config_sha256"])
        if index % 8 == 0:
            print(f"Cached final test {index}/64", flush=True)
    _assemble_split(folder, design, "test")
    if sha(selection_path) != selection_hash or source_hashes() != base["source_fingerprints"]:
        raise RuntimeError("Frozen final choices or data sources changed during test generation")
    names = ["geometry.json", "test.npz"] + [f"cache/{row['id']}.{extension}" for row in entries for extension in ("npz", "json")]
    manifest = {"status": "test_data_ready", "training_manifest_sha256": sha(folder / "manifest.json"),
                "frozen_selection_sha256": selection_hash, "frozen_selection_path": str(selection_path.resolve()),
                "config_sha256": base["config_sha256"],
                "source_fingerprints": source_hashes(), "record_count": 64,
                "artifacts_sha256": {name: sha(folder / name) for name in names}}
    write_json(folder / "test_manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default=str(ROOT / "configs/patch_nn_n6_v1.json"))
    parser.add_argument("--workers", type=int, default=1); parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args(); generate(arguments.config, arguments.workers, arguments.resume)
