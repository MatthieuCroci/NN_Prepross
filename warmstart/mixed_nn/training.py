"""Mixed-size assisted/physics training with bounded caches and epoch recovery.

    python3 -m warmstart.mixed_nn.training --config configs/mixed_nn_v1.json
    python3 -m warmstart.mixed_nn.training --config configs/mixed_nn_v1.json --resume

Training accesses only train/validation metadata and cached local objectives.
Selection minimizes equal-per-size validation Q/max(Qfield,floor). No global
convergence times or final-test outcomes enter model selection. A crash during
an epoch resumes from its preceding completed epoch, including optimizer,
scheduler, random-generator, best-checkpoint, and history state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import time

import numpy as np
import torch

from .model import MixedChainNN, circular_loss, load_model, predict_angles
from .objective import StreamedPatchReward


ROOT = Path(__file__).resolve().parents[2]
TRAINING_SOURCES = ("warmstart/mixed_nn/model.py", "warmstart/mixed_nn/objective.py",
                    "warmstart/mixed_nn/training.py", "warmstart/mixed_nn/data.py",
                    "warmstart/mixed_nn/evaluate.py")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _model(config):
    architecture = config["architecture"]
    model = MixedChainNN(config["input_bounds"], architecture["width"], architecture["depth"], architecture["size_bounds"])
    if model.architecture != architecture:
        raise ValueError("Configured architecture differs from the implemented model")
    model.training_sizes = list(config["sizes"])
    return model


def validate_config(config):
    if (config.get("schema_version") != 1 or config.get("beta") != .75 or config.get("J") != 1.
            or config.get("dynamics_buffer") != 3 or config.get("thermal_buffer") != 4 or config.get("tau") != 4.):
        raise ValueError("Trainer requires the declared beta=.75, J=1, tau=4, buffer3/4 protocol")
    model = _model(config)
    sizes = config["sizes"]
    if (not isinstance(sizes, list) or not sizes or len(set(sizes)) != len(sizes)
            or any(type(n) is not int or not model.size_bounds[0] <= n <= model.size_bounds[1] for n in sizes)):
        raise ValueError("Training sizes must be distinct integers within model size bounds")
    settings = config["training"]
    for name in ("warmup_epochs", "physics_epochs", "batch_size", "validation_every", "cache_bytes"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("warmup_learning_rate", "physics_learning_rate", "physics_final_learning_rate", "gradient_clip_norm"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (settings["scheduler"] != "cosine" or settings["physics_final_learning_rate"] > settings["physics_learning_rate"]
            or settings["selection_metric"] != "equal_size_mean_normalized_reward"
            or settings.get("evaluate_untrained") is not True or settings.get("evaluate_warmup_end") is not True):
        raise ValueError("Unsupported scheduler or validation/selection convention")
    seeds = settings["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2 ** 32 for seed in seeds)):
        raise ValueError("Training seeds must be distinct integers below2**32")
    if config.get("field_reward_floor") != 1e-12:
        raise ValueError("Expected the predeclared field-reward floor1e-12")
    for n in sizes:
        counts = config["splits"][str(n)]
        if any(type(counts[split]) is not int or counts[split] < 1 for split in ("train", "validation", "test")):
            raise ValueError("Every declared size requires positive split counts")
        if counts["train"] % settings["batch_size"]:
            raise ValueError("Training counts must divide into equal homogeneous-size batches")


def _groups(records, sizes):
    if not isinstance(records, list) or not records or len({row["id"] for row in records}) != len(records):
        raise ValueError("Require nonempty lightweight records with unique IDs")
    if set(row["n"] for row in records) != set(sizes):
        raise ValueError("Record sizes differ from the declared training sizes")
    groups = {}
    for n in sizes:
        rows = [row for row in records if row["n"] == n]
        features = np.asarray([row["features"] for row in rows], dtype=np.float64)
        angles = np.asarray([row["teacher_angles"] for row in rows], dtype=np.float64)
        field = np.asarray([row["field_reward"] for row in rows], dtype=np.float64)
        teacher = np.asarray([row["teacher_reward"] for row in rows], dtype=np.float64)
        if (features.shape != (len(rows), n + 1) or angles.shape != (len(rows), n)
                or not all(np.isfinite(value).all() for value in (features, angles, field, teacher))
                or np.any(field < 0) or np.any(teacher < 0)):
            raise ValueError(f"Invalid metadata arrays for n={n}")
        groups[n] = {"records": rows, "ids": [row["id"] for row in rows], "features": features,
                     "features_tensor": torch.from_numpy(features), "teacher_angles": angles,
                     "teacher_tensor": torch.from_numpy(angles), "field_reward": field, "teacher_reward": teacher}
    return groups


def homogeneous_batches(groups, batch_size, generator):
    """Visit each record once; randomize records within sizes and batch order."""
    batches = []
    for n, group in groups.items():
        for indices in torch.randperm(len(group["ids"]), generator=generator).split(batch_size):
            if len(indices) != batch_size:
                raise ValueError("This protocol requires equal-sized training batches")
            batches.append((n, indices))
    return [batches[index] for index in torch.randperm(len(batches), generator=generator).tolist()]


def _metrics(model, groups, reward, batch_size, floor):
    by_size, predictions = {}, {}
    for n, group in groups.items():
        theta = predict_angles(model, group["features"])
        raw_chunks = []
        with torch.no_grad():
            for start in range(0, len(theta), batch_size):
                end = start + batch_size
                raw_chunks.append(reward.raw_costs(torch.from_numpy(theta[start:end]), group["ids"][start:end]).numpy())
        raw = np.concatenate(raw_chunks)
        normalized = raw / np.maximum(group["field_reward"], floor)
        teacher_ratio = raw / np.maximum(group["teacher_reward"], floor)
        delta = theta - group["teacher_angles"]
        by_size[str(n)] = {"count": len(theta), "raw_reward_mean": float(raw.mean()),
                           "normalized_reward_mean": float(normalized.mean()),
                           "reward_over_teacher_mean": float(teacher_ratio.mean()),
                           "circular_teacher_loss": float(np.mean(2 * np.sin(delta / 2) ** 2)),
                           "angle_mae_radians": float(np.mean(np.abs(np.arctan2(np.sin(delta), np.cos(delta))))) }
        predictions[str(n)] = {"ids": group["ids"], "theta": theta.tolist(), "raw_reward": raw.tolist()}
    score = float(np.mean([value["normalized_reward_mean"] for value in by_size.values()]))
    if not np.isfinite(score) or score < 0:
        raise ArithmeticError("Nonfinite or negative validation reward")
    summary = {"equal_size_mean_normalized_reward": score,
               "equal_size_mean_reward_over_teacher": float(np.mean([value["reward_over_teacher_mean"] for value in by_size.values()])),
               "equal_size_mean_circular_teacher_loss": float(np.mean([value["circular_teacher_loss"] for value in by_size.values()])),
               "by_size": by_size}
    return summary, predictions


def _verify_completed_seed(folder, provenance):
    manifest = json.loads((folder / "seed_manifest.json").read_text())
    if manifest.get("status") != "completed" or manifest["provenance_sha256"] != _canonical_hash(provenance):
        raise ValueError("Completed seed provenance changed")
    for name, digest in manifest["artifacts_sha256"].items():
        if _sha(folder / name) != digest:
            raise ValueError(f"Completed seed artifact changed: {name}")
    return json.loads((folder / "summary.json").read_text())


def fit_seed(seed, training_records, validation_records, config, case_store, folder,
             provenance=None, resume=False, epoch_callback=None):
    """Train one seed; optional callback after a committed epoch supports tests.

    Production calls use no callback. The callback cannot alter saved epoch
    state; an exception leaves resume.pt at the just-completed epoch.
    """
    folder = Path(folder)
    provenance = _jsonable(provenance or {})
    if folder.exists() and not resume:
        raise FileExistsError(f"Seed directory already exists: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "seed_manifest.json").exists():
        return _verify_completed_seed(folder, provenance)
    started = time.perf_counter()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    settings = config["training"]
    model = _model(config)
    training = _groups(training_records, config["sizes"])
    validation = _groups(validation_records, config["sizes"])
    if set(row["id"] for row in training_records) & set(row["id"] for row in validation_records):
        raise ValueError("Training and validation IDs overlap")
    reward = StreamedPatchReward(case_store, config["field_reward_floor"])
    history, checks = [], []
    best_score, best_payload, best_predictions = float("inf"), None, None
    global_epoch = 0
    training_seconds = metric_seconds = previous_wall_seconds = 0.
    resume_state = None
    if resume and (folder / "resume.pt").exists():
        resume_state = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        if (resume_state.get("resume_schema_version") != 1 or resume_state["seed"] != seed
                or resume_state["config_sha256"] != _canonical_hash(config)
                or resume_state["provenance_sha256"] != _canonical_hash(provenance)):
            raise ValueError("Recovery checkpoint seed/config/provenance mismatch")
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        generator.set_state(resume_state["batch_generator_state"])
        torch.set_rng_state(resume_state["torch_rng_state"])
        history, checks = resume_state["history"], resume_state["validation_checks"]
        global_epoch = resume_state["global_epoch"]
        best_score, best_payload, best_predictions = (resume_state["best_score"], resume_state["best_checkpoint"],
                                                     resume_state["best_predictions"])
        training_seconds, metric_seconds = resume_state["training_update_seconds"], resume_state["metric_seconds"]
        previous_wall_seconds = resume_state["active_wall_seconds"]
        if best_payload is not None:
            _save_checkpoint(folder / "best.pt", best_payload)
        print(f"Recovered seed {seed} after {resume_state['stage']} epoch {resume_state['epoch']}", flush=True)

    def checkpoint(stage, epoch, validation_summary):
        return {"schema_version": 1, "architecture": model.architecture, "model_details": model.model_details,
                "input_bounds": model.input_bounds, "training_sizes": list(config["sizes"]),
                "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                "seed": int(seed), "stage": stage, "epoch": int(epoch), "global_epoch": int(global_epoch),
                "validation_summary": _jsonable(validation_summary), "training_settings": _jsonable(settings),
                "provenance": provenance, "selection_metric": settings["selection_metric"], "test_evaluated": False,
                "physics": {key: config[key] for key in ("beta", "J", "tau", "dynamics_buffer", "thermal_buffer", "rate_normalization")},
                "normalization": "Q/max(Q_field,1e-12)", "size_balancing": "equal_mean_across_declared_sizes",
                "adam_moments_reset_between_stages": True}

    def validate(stage, epoch):
        nonlocal best_score, best_payload, best_predictions, metric_seconds
        model.eval()
        metric_started = time.perf_counter()
        train_metrics, _ = _metrics(model, training, reward, settings["batch_size"], config["field_reward_floor"])
        val_metrics, predictions = _metrics(model, validation, reward, settings["batch_size"], config["field_reward_floor"])
        elapsed = time.perf_counter() - metric_started
        metric_seconds += elapsed
        row = {"stage": stage, "epoch": int(epoch), "global_epoch": int(global_epoch),
               "training": train_metrics, "validation": val_metrics, "evaluation_seconds": elapsed}
        checks.append(row)
        score = val_metrics[settings["selection_metric"]]
        improved = score < best_score
        if improved:
            best_score, best_payload, best_predictions = score, checkpoint(stage, epoch, val_metrics), predictions
        size_scores = ", ".join(f"n{n}={val_metrics['by_size'][str(n)]['normalized_reward_mean']:.5g}" for n in config["sizes"])
        print(f"seed {seed}; {stage} epoch {epoch}; validation equal-size Q/Qfield {score:.7g}; {size_scores}", flush=True)
        return improved

    def persist(stage, epoch, optimizer, scheduler, improved=False, write_history=False):
        state = {"resume_schema_version": 1, "seed": seed, "stage": stage, "epoch": epoch,
                 "global_epoch": global_epoch, "config_sha256": _canonical_hash(config),
                 "provenance_sha256": _canonical_hash(provenance), "model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(),
                 "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
                 "batch_generator_state": generator.get_state(), "torch_rng_state": torch.get_rng_state(),
                 "history": history, "validation_checks": checks, "best_score": best_score,
                 "best_checkpoint": best_payload, "best_predictions": best_predictions,
                 "training_update_seconds": training_seconds, "metric_seconds": metric_seconds,
                 "active_wall_seconds": previous_wall_seconds + time.perf_counter() - started}
        _save_checkpoint(folder / "resume.pt", state)
        if improved:
            _save_checkpoint(folder / "best.pt", best_payload)
        if write_history:
            _write_json(folder / "history.json", history)
            _write_json(folder / "validation_checks.json", checks)
        _write_json(folder / "progress.json", {"status": "training", "seed": seed, "stage": stage,
                     "epoch": epoch, "global_epoch": global_epoch, "best_validation_score": best_score,
                     "best_stage": best_payload["stage"], "best_epoch": best_payload["epoch"],
                     "elapsed_active_seconds": state["active_wall_seconds"], "test_loaded": False})

    if resume_state is None:
        validate("initial", 0)
    stages = (("warmup", settings["warmup_epochs"], settings["warmup_learning_rate"]),
              ("physics", settings["physics_epochs"], settings["physics_learning_rate"]))
    total_count, size_count = len(training_records), len(training)
    for stage_index, (stage, epochs, learning_rate) in enumerate(stages):
        if resume_state is not None and stage_index < (0 if resume_state["stage"] == "warmup" else 1):
            continue
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                     eta_min=settings["physics_final_learning_rate"]) if stage == "physics" else None)
        start_epoch = 1
        if resume_state is not None and resume_state["stage"] == stage:
            optimizer.load_state_dict(resume_state["optimizer_state_dict"])
            if scheduler is not None:
                scheduler.load_state_dict(resume_state["scheduler_state_dict"])
            start_epoch = resume_state["epoch"] + 1
        elif stage == "warmup":
            persist(stage, 0, optimizer, scheduler, improved=True, write_history=True)
        for epoch in range(start_epoch, epochs + 1):
            update_started = time.perf_counter()
            model.train()
            weighted_loss, maximum_gradient = 0., 0.
            per_size_sum = {n: 0. for n in training}
            lr_used = float(optimizer.param_groups[0]["lr"])
            for n, indices in homogeneous_batches(training, settings["batch_size"], generator):
                group = training[n]
                identifiers = [group["ids"][index] for index in indices.tolist()]
                optimizer.zero_grad(set_to_none=True)
                prediction = model(group["features_tensor"][indices])
                base_loss = (circular_loss(prediction, group["teacher_tensor"][indices]) if stage == "warmup"
                             else reward(prediction, identifiers).mean())
                weight = total_count / (size_count * len(group["ids"]))
                loss = base_loss * weight
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
                optimizer.step()
                weighted_loss += float(loss.detach()) * len(indices)
                per_size_sum[n] += float(base_loss.detach()) * len(indices)
                maximum_gradient = max(maximum_gradient, float(norm))
            if scheduler is not None:
                scheduler.step()
            elapsed = time.perf_counter() - update_started
            training_seconds += elapsed
            global_epoch += 1
            history.append({"stage": stage, "epoch": epoch, "global_epoch": global_epoch,
                            "mean_training_loss": weighted_loss / total_count, "learning_rate": lr_used,
                            "per_size_mean_training_loss": {str(n): per_size_sum[n] / len(training[n]["ids"]) for n in training},
                            "maximum_unclipped_gradient_norm": maximum_gradient, "update_seconds": elapsed,
                            "loss_kind": "equal_size_circular_imitation" if stage == "warmup" else "equal_size_Q_over_field_Q"})
            checked = (stage == "warmup" and epoch == epochs) or (stage == "physics" and
                       (epoch % settings["validation_every"] == 0 or epoch == epochs))
            improved = validate(stage, epoch) if checked else False
            persist(stage, epoch, optimizer, scheduler, improved, write_history=checked or epoch % 50 == 0)
            if not checked and epoch % 50 == 0:
                print(f"seed {seed}; {stage} epoch {epoch}; equal-size loss {weighted_loss/total_count:.7g}; "
                      f"epoch {elapsed:.3f}s", flush=True)
            if epoch_callback is not None:
                epoch_callback({"seed": seed, "stage": stage, "epoch": epoch, "global_epoch": global_epoch})

    _save_checkpoint(folder / "last.pt", checkpoint("physics", settings["physics_epochs"], checks[-1]["validation"]))
    _save_checkpoint(folder / "best.pt", best_payload)
    best_model, metadata = load_model(folder / "best.pt")
    for n, group in validation.items():
        theta = predict_angles(best_model, group["features"])
        expected = best_predictions[str(n)]
        if not np.array_equal(theta, np.asarray(expected["theta"], dtype=np.float64)):
            raise ArithmeticError("Reloaded checkpoint changed the selected validation predictions")
        raw = np.asarray(expected["raw_reward"], dtype=np.float64)
        np.savez_compressed(folder / f"validation_predictions_n{n:02d}.npz", ids=np.asarray(group["ids"]),
                            features=group["features"], theta_predicted=theta, theta_teacher=group["teacher_angles"],
                            predicted_reward=raw, teacher_reward=group["teacher_reward"], field_reward=group["field_reward"])
    result = {"status": "completed", "seed": seed, "best_stage": metadata["stage"], "best_epoch": metadata["epoch"],
              "best_global_epoch": metadata["global_epoch"], "best_validation_score": best_score,
              "best_validation_reward": metadata["validation_summary"], "parameter_count": sum(p.numel() for p in model.parameters()),
              "validation_check_count": len(checks), "training_update_seconds": training_seconds,
              "reward_and_angle_metric_seconds": metric_seconds,
              "wall_seconds": previous_wall_seconds + time.perf_counter() - started,
              "best_checkpoint": str((folder / "best.pt").resolve()), "training_sizes": list(config["sizes"]),
              "initial_validation": checks[0]["validation"], "last_validation": checks[-1]["validation"],
              "reward_diagnostics_this_invocation": reward.diagnostics(), "test_evaluated": False, "test_loaded": False}
    _write_json(folder / "history.json", history)
    _write_json(folder / "validation_checks.json", checks)
    _write_json(folder / "summary.json", result)
    _write_json(folder / "progress.json", {"status": "completed", "seed": seed,
                "global_epoch": global_epoch, "best_validation_score": best_score, "test_loaded": False})
    _write_json(folder / "seed_manifest.json", {"status": "completed", "provenance_sha256": _canonical_hash(provenance),
                "artifacts_sha256": {path.name: _sha(path) for path in sorted(folder.iterdir())
                                     if path.is_file() and path.name != "seed_manifest.json" and not path.name.endswith(".tmp")}})
    return result


def train(config_path, resume=False):
    from .data import CaseStore, audit_dataset, load_split
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    validate_config(config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, output = ROOT / config["dataset_directory"], ROOT / config["run_directory"]
    dataset_manifest_path = dataset / "manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text())
    dataset_hash = _sha(dataset_manifest_path)
    if (dataset_manifest.get("status") != "train_validation_ready"
            or dataset_manifest.get("config_sha256") != _canonical_hash(config)
            or dataset_manifest.get("test_physics_generated") is not False):
        raise ValueError("Require a matching frozen train/validation dataset")
    source_names = set(TRAINING_SOURCES) | set(dataset_manifest["source_fingerprints"])
    sources = {name: _sha(ROOT / name) for name in sorted(source_names)}
    for name, digest in dataset_manifest["source_fingerprints"].items():
        if sources[name] != digest:
            raise ValueError(f"Frozen dataset source changed: {name}")
    provenance = {"config_sha256": _canonical_hash(config), "config_file_sha256": _sha(config_path),
                  "dataset_manifest_sha256": dataset_hash, "source_fingerprints": sources,
                  "dataset_directory": str(dataset.resolve())}
    manifest_path = output / "manifest.json"
    if output.exists() and any(output.iterdir()):
        if not resume or not manifest_path.exists():
            raise FileExistsError("Nonempty training directory requires --resume and matching manifest")
        manifest = json.loads(manifest_path.read_text())
        if manifest["provenance"] != provenance:
            raise ValueError("Resume requires unchanged config, source, and dataset fingerprints")
        if manifest["status"] == "completed":
            for name, digest in manifest["artifacts_sha256"].items():
                if _sha(output / name) != digest:
                    raise ValueError(f"Completed run artifact changed: {name}")
            return json.loads((output / "summary.json").read_text())
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest = {"schema_version": 1, "status": "preparing", "provenance": provenance,
                    "test_evaluated": False, "test_loaded": False,
                    "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                                    "device": "cpu", "dtype": "float64", "torch_threads": 1,
                                    "deterministic_algorithms": True}, "active_wall_seconds_previous_invocations": 0.}
        _write_json(output / "config.json", config)
        _write_json(manifest_path, manifest)
    if (dataset / "test_manifest.json").exists() or (dataset / "test.json").exists():
        raise PermissionError("Training cannot run after held-out test physics has been generated")
    started = time.perf_counter()
    audit_started = time.perf_counter()
    audit = audit_dataset(dataset, verify_cache_hashes=True, include_test=False)
    training, validation = load_split(dataset, "train"), load_split(dataset, "validation")
    for split, records in (("train", training), ("validation", validation)):
        for n in config["sizes"]:
            if sum(row["n"] == n for row in records) != config["splits"][str(n)][split]:
                raise ValueError(f"Wrong {split} count for n={n}")
    store = CaseStore(dataset, cache_bytes=config["training"]["cache_bytes"], allow_test=False)
    manifest.update(status="training", training_count=len(training), validation_count=len(validation),
                    data_audit_seconds_this_invocation=time.perf_counter() - audit_started,
                    data_audit=_jsonable(audit), cache_budget_bytes=config["training"]["cache_bytes"])
    _write_json(manifest_path, manifest)
    try:
        results = [fit_seed(seed, training, validation, config, store, output / f"seed_{seed}",
                            provenance=provenance, resume=resume) for seed in config["training"]["seeds"]]
        chosen = min(results, key=lambda row: row["best_validation_score"])
        shutil.copyfile(chosen["best_checkpoint"], output / "selected.pt")
        if (_sha(dataset_manifest_path) != dataset_hash or _sha(config_path) != provenance["config_file_sha256"]
                or any(_sha(ROOT / name) != digest for name, digest in sources.items())):
            raise RuntimeError("Frozen config/data/source changed during training")
        selection = {"schema_version": 1, "status": "checkpoint_selected", "seed": chosen["seed"],
                     "stage": chosen["best_stage"], "epoch": chosen["best_epoch"], "global_epoch": chosen["best_global_epoch"],
                     "selection_metric": config["training"]["selection_metric"],
                     "validation_summary": chosen["best_validation_reward"],
                     "checkpoint_path": str((output / "selected.pt").resolve()), "checkpoint_sha256": _sha(output / "selected.pt"),
                     "training_manifest_sha256": dataset_hash, "config_sha256": _canonical_hash(config),
                     "training_sizes": list(config["sizes"]), "test_evaluated": False,
                     "tie_rule": "earliest_checkpoint_then_first_configured_seed_on_exact_ties"}
        _write_json(output / "selection.json", selection)
        active = manifest["active_wall_seconds_previous_invocations"] + time.perf_counter() - started
        summary = {"status": "completed", "selected": selection, "seeds": results,
                   "training_and_validation_active_wall_seconds": active, "cache": store.diagnostics(),
                   "test_evaluated": False, "test_loaded": False,
                   "selection_scope": "equal_size_cached_reward; global convergence times are not used"}
        _write_json(output / "summary.json", summary)
        manifest.update(status="completed", selected=selection, active_wall_seconds=active,
                        artifacts_sha256={str(path.relative_to(output)): _sha(path) for path in sorted(output.rglob("*"))
                                          if path.is_file() and path != manifest_path and not path.name.endswith(".tmp")})
        _write_json(manifest_path, manifest)
        print(f"Selected seed {selection['seed']}, {selection['stage']} epoch {selection['epoch']}; "
              f"validation equal-size Q/Qfield {chosen['best_validation_score']:.7g}", flush=True)
        return summary
    except BaseException as error:
        manifest.update(status="interrupted", last_error_type=type(error).__name__, last_error=str(error),
                        active_wall_seconds_previous_invocations=manifest["active_wall_seconds_previous_invocations"]
                        + time.perf_counter() - started)
        _write_json(manifest_path, manifest)
        raise
    finally:
        store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/mixed_nn_v1.json"))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    train(arguments.config, resume=arguments.resume)
