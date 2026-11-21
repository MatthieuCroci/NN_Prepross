"""Assisted warmup then cached-physics training, selected by validation times.

    python3 -m warmstart.patch_nn.training --config configs/patch_nn_n6_v1.json

Only train and validation splits are loaded. The validation callback performs
physical evaluation but contributes no gradients. Final-test generation and
comparison belong to the separate evaluation stage after choices are frozen.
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

from .model import ReflectionChainNN, circular_loss, load_model, predict_angles
from .objective import CachedPatchReward


ROOT = Path(__file__).resolve().parents[2]
TRAINING_SOURCES = ("warmstart/patch_nn/model.py", "warmstart/patch_nn/objective.py",
                    "warmstart/patch_nn/training.py", "warmstart/patch_nn/data.py", "warmstart/patch_nn/evaluate.py")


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
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def validate_config(config):
    if config.get("schema_version") != 1 or config.get("n") != 6 or config.get("beta") != .75:
        raise ValueError("Trainer supports the declared fixed n=6, beta=.75 protocol")
    architecture = config["architecture"]
    model = ReflectionChainNN(config["input_bounds"], architecture["width"], architecture["depth"])
    if architecture != model.architecture:
        raise ValueError("Configuration architecture does not match the model")
    settings = config["training"]
    for name in ("warmup_epochs", "physics_epochs", "batch_size", "validation_every"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("warmup_learning_rate", "physics_learning_rate", "physics_final_learning_rate", "gradient_clip_norm"):
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if (settings["scheduler"] != "cosine" or settings["physics_final_learning_rate"] > settings["physics_learning_rate"]
            or settings["selection_metric"] != "mean_ratio"
            or settings.get("evaluate_untrained") is not True or settings.get("evaluate_warmup_end") is not True):
        raise ValueError("Unexpected scheduler or validation/selection convention")
    seeds = settings["seeds"]
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2 ** 32 for seed in seeds)):
        raise ValueError("Seeds must be distinct nonnegative integers below 2**32")
    if config.get("field_reward_floor") != 1e-12:
        raise ValueError("Expected the frozen field-reward normalization floor")


def _cache(data, floor):
    return CachedPatchReward(data["operators"], data["geometry"], data["target"],
                             data["field_reward"], floor=floor, n=6)


def _metrics(prediction, data, reward, batch_size):
    angles = torch.as_tensor(prediction, dtype=torch.float64)
    with torch.no_grad():
        raw = torch.cat([reward.raw_costs(angles[indices], indices)
                         for indices in torch.arange(len(angles)).split(batch_size)]).cpu().numpy()
    field = np.maximum(data["field_reward"], reward.floor)
    teacher = np.maximum(data["teacher_reward"], reward.floor)
    error = np.arctan2(np.sin(prediction - data["teacher_angles"]), np.cos(prediction - data["teacher_angles"]))
    return {"raw_reward_mean": float(np.mean(raw)), "normalized_reward_mean": float(np.mean(raw / field)),
            "reward_over_teacher_mean": float(np.mean(raw / teacher)),
            "circular_teacher_loss": float(np.mean(2 * np.sin(error / 2) ** 2)),
            "angle_mae_radians": float(np.mean(np.abs(error)))}, raw


def _physical_validation(callback, prediction):
    measured = callback.evaluate(prediction) if hasattr(callback, "evaluate") else callback(prediction)
    if not isinstance(measured, dict) or not all(name in measured for name in ("times", "ratios", "summary")):
        raise ValueError("Validation callback must return times, ratios, and summary")
    times, ratios = np.asarray(measured["times"], float), np.asarray(measured["ratios"], float)
    score = measured["summary"]["mean_ratio"]
    if (times.shape != (len(prediction),) or ratios.shape != times.shape
            or not np.isfinite(times).all() or not np.isfinite(ratios).all()
            or (times <= 0).any() or (ratios <= 0).any() or not np.isfinite(score)
            or not np.isclose(score, ratios.mean(), rtol=1e-12, atol=1e-12)):
        raise ArithmeticError("Invalid or inconsistent physical validation result")
    return _jsonable(measured)


def fit_seed(seed, training, validation, config, validation_callback, folder, provenance=None,
             training_reward=None, validation_reward=None):
    """Fit one seed using only supplied train/validation arrays and callbacks."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    settings, architecture = config["training"], config["architecture"]
    model = ReflectionChainNN(config["input_bounds"], architecture["width"], architecture["depth"])
    if model.architecture != architecture:
        raise ValueError("Architecture mismatch")
    training_reward = _cache(training, config["field_reward_floor"]) if training_reward is None else training_reward
    validation_reward = _cache(validation, config["field_reward_floor"]) if validation_reward is None else validation_reward
    features = torch.as_tensor(training["features"], dtype=torch.float64)
    teachers = torch.as_tensor(training["teacher_angles"], dtype=torch.float64)
    history, validation_checks = [], []
    best_score = float("inf")
    best_row = best_prediction = best_measured = best_raw = None
    training_seconds = metric_seconds = physical_seconds = 0.
    global_epoch = 0

    def checkpoint(stage, epoch, row):
        return {"schema_version": 1, "architecture": model.architecture, "input_bounds": model.input_bounds,
                "model_state_dict": model.state_dict(), "seed": int(seed), "stage": stage, "epoch": int(epoch),
                "global_epoch": int(global_epoch), "validation": row,
                "training_settings": _jsonable(settings), "provenance": _jsonable(provenance or {}),
                "selection_metric": "validation_mean_time_ratio", "test_evaluated": False,
                "physics_reward": {"dynamics_buffer": 3, "thermal_buffer": 4, "beta": .75, "tau": 4.,
                                   "normalization": "Q/max(Q_field,1e-12)"},
                "adam_moments_reset_between_stages": True}

    def validate(stage, epoch):
        nonlocal best_score, best_row, best_prediction, best_measured, best_raw, metric_seconds, physical_seconds
        model.eval()
        metric_started = time.perf_counter()
        train_prediction = predict_angles(model, training["features"])
        prediction = predict_angles(model, validation["features"])
        train_metrics, _ = _metrics(train_prediction, training, training_reward, settings["batch_size"])
        validation_metrics, raw = _metrics(prediction, validation, validation_reward, settings["batch_size"])
        metric_seconds += time.perf_counter() - metric_started
        physical_started = time.perf_counter()
        measured = _physical_validation(validation_callback, prediction)
        physical_elapsed = time.perf_counter() - physical_started
        physical_seconds += physical_elapsed
        row = {"stage": stage, "epoch": int(epoch), "global_epoch": int(global_epoch),
               "training": train_metrics, "validation_reward": validation_metrics,
               "validation_time": measured["summary"], "physical_validation_seconds": physical_elapsed}
        validation_checks.append({**row, "times": measured["times"], "ratios": measured["ratios"],
                                  "diagnostics": measured.get("diagnostics", [])})
        score = float(measured["summary"]["mean_ratio"])
        if score < best_score:  # Exact ties preserve the earliest evaluated checkpoint.
            best_score, best_row = score, row
            best_prediction, best_measured, best_raw = prediction.copy(), measured, raw.copy()
            _save_checkpoint(folder / "best.pt", checkpoint(stage, epoch, row))
        _write_json(folder / "history.json", history)
        _write_json(folder / "validation_checks.json", validation_checks)
        print(f"seed {seed}; {stage} epoch {epoch}; train Q/Qfield {train_metrics['normalized_reward_mean']:.6g}; "
              f"validation mean time ratio {score:.6f}", flush=True)
        return row

    last_row = validate("initial", 0)
    for stage, epochs, learning_rate in (("warmup", settings["warmup_epochs"], settings["warmup_learning_rate"]),
                                         ("physics", settings["physics_epochs"], settings["physics_learning_rate"])):
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs,
                     eta_min=settings["physics_final_learning_rate"]) if stage == "physics" else None)
        for epoch in range(1, epochs + 1):
            update_started = time.perf_counter()
            model.train()
            order = torch.randperm(len(features), generator=generator)
            weighted_loss, maximum_gradient = 0., 0.
            lr_used = float(optimizer.param_groups[0]["lr"])
            for indices in order.split(settings["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                prediction = model(features[indices])
                loss = (circular_loss(prediction, teachers[indices]) if stage == "warmup"
                        else training_reward(prediction, indices).mean())
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
                optimizer.step()
                weighted_loss += float(loss.detach()) * len(indices)
                maximum_gradient = max(maximum_gradient, float(norm))
            if scheduler is not None:
                scheduler.step()
            elapsed = time.perf_counter() - update_started
            training_seconds += elapsed
            global_epoch += 1
            history.append({"stage": stage, "epoch": epoch, "global_epoch": global_epoch,
                            "mean_training_loss": weighted_loss / len(features), "learning_rate": lr_used,
                            "maximum_unclipped_gradient_norm": maximum_gradient, "update_seconds": elapsed,
                            "loss_kind": "circular_teacher_imitation" if stage == "warmup" else "mean_Q_over_field_Q"})
            check = (stage == "warmup" and epoch == epochs) or (stage == "physics" and
                      (epoch % settings["validation_every"] == 0 or epoch == epochs))
            if check:
                last_row = validate(stage, epoch)
            elif epoch % 50 == 0:
                _write_json(folder / "history.json", history)
                print(f"seed {seed}; {stage} epoch {epoch}; loss {weighted_loss / len(features):.6g}", flush=True)
    _save_checkpoint(folder / "last.pt", checkpoint("physics", settings["physics_epochs"], last_row))
    best_model, metadata = load_model(folder / "best.pt")
    replay = predict_angles(best_model, validation["features"])
    if not np.array_equal(replay, best_prediction):
        raise ArithmeticError("Reloaded checkpoint changed the validated predictions")
    np.savez_compressed(folder / "validation_predictions.npz", ids=validation["ids"], features=validation["features"],
                        theta_predicted=replay, theta_teacher=validation["teacher_angles"],
                        time_predicted=np.asarray(best_measured["times"]), time_ratio=np.asarray(best_measured["ratios"]),
                        predicted_reward=best_raw, teacher_reward=validation["teacher_reward"], field_reward=validation["field_reward"])
    result = {"seed": int(seed), "best_stage": metadata["stage"], "best_epoch": metadata["epoch"],
              "best_global_epoch": metadata["global_epoch"], "best_validation_time": best_measured["summary"],
              "best_validation_reward": best_row["validation_reward"],
              "parameter_count": sum(parameter.numel() for parameter in best_model.parameters()),
              "validation_check_count": len(validation_checks), "training_update_seconds": training_seconds,
              "reward_and_angle_metric_seconds": metric_seconds, "physical_validation_seconds": physical_seconds,
              "wall_seconds": time.perf_counter() - started, "best_checkpoint": str((folder / "best.pt").resolve()),
              "initial_validation_time": validation_checks[0]["validation_time"],
              "last_validation_time": validation_checks[-1]["validation_time"], "test_evaluated": False}
    _write_json(folder / "summary.json", result)
    return result


def train(config_path, dataset_dir=None, run_dir=None, validation_callback=None):
    from .data import load_split
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    validate_config(config)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = Path(dataset_dir).resolve() if dataset_dir is not None else (ROOT / config["dataset_directory"]).resolve()
    output = Path(run_dir).resolve() if run_dir is not None else (ROOT / config["run_directory"]).resolve()
    if not output.is_relative_to(ROOT / "runs"):
        raise ValueError("Training outputs must be under this project's runs directory")
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing training run")
    dataset_manifest_path = dataset / "manifest.json"
    dataset_manifest_hash = _sha(dataset_manifest_path)
    dataset_manifest = json.loads(dataset_manifest_path.read_text())
    if (dataset_manifest.get("status") != "train_validation_ready"
            or dataset_manifest.get("config_sha256") != _canonical_hash(config)
            or dataset_manifest.get("test_physics_generated") is not False
            or (dataset / "test_manifest.json").exists() or (dataset / "test.npz").exists()):
        raise ValueError("Expected matching frozen train/validation caches with untouched final test")
    source_names = set(TRAINING_SOURCES) | set(dataset_manifest["source_fingerprints"])
    source_fingerprints = {name: _sha(ROOT / name) for name in sorted(source_names)}
    for name, digest in dataset_manifest["source_fingerprints"].items():
        if source_fingerprints[name] != digest:
            raise ValueError(f"Frozen data source changed: {name}")
    provenance = {"config_sha256": _canonical_hash(config), "config_file_sha256": _sha(config_path),
                  "dataset_manifest_sha256": dataset_manifest_hash, "source_fingerprints": source_fingerprints,
                  "dataset_directory": str(dataset)}
    loading_started = time.perf_counter()
    training, validation = load_split(dataset, "train"), load_split(dataset, "validation")
    if len(training["features"]) != config["splits"]["train"] or len(validation["features"]) != config["splits"]["validation"]:
        raise ValueError("Loaded split counts disagree with frozen protocol")
    training_reward, validation_reward = _cache(training, config["field_reward_floor"]), _cache(validation, config["field_reward_floor"])
    loading_seconds = time.perf_counter() - loading_started
    output.mkdir(parents=True)
    _write_json(output / "config.json", config)
    manifest = {"schema_version": 1, "status": "preparing_validation", "provenance": provenance,
                "training_count": len(training["features"]), "validation_count": len(validation["features"]),
                "test_evaluated": False, "test_loaded": False,
                "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                                "dtype": "float64", "device": "cpu", "torch_threads": torch.get_num_threads(),
                                "deterministic_algorithms": True},
                "cache_loading_seconds": loading_seconds,
                "training_cache": training_reward.diagnostics(), "validation_cache": validation_reward.diagnostics()}
    _write_json(output / "manifest.json", manifest)
    validation_started = time.perf_counter()
    if validation_callback is None:
        from .evaluate import ValidationEvaluator
        validation_callback = ValidationEvaluator(dataset, config)
    validation_setup_seconds = time.perf_counter() - validation_started
    if hasattr(validation_callback, "reference_diagnostics"):
        _write_json(output / "validation_reference.json", {"teacher_times": validation_callback.teacher_times,
                    "diagnostics": validation_callback.reference_diagnostics})
    manifest.update(status="training", validation_reference_setup_seconds=validation_setup_seconds)
    _write_json(output / "manifest.json", manifest)
    started = time.perf_counter()
    results = [fit_seed(seed, training, validation, config, validation_callback, output / f"seed_{seed}", provenance,
                        training_reward, validation_reward) for seed in config["training"]["seeds"]]
    # Stable min preserves the configured seed order on equal validation means.
    chosen = min(results, key=lambda row: row["best_validation_time"]["mean_ratio"])
    shutil.copyfile(chosen["best_checkpoint"], output / "selected.pt")
    if (_sha(dataset_manifest_path) != dataset_manifest_hash or _sha(config_path) != provenance["config_file_sha256"]
            or any(_sha(ROOT / name) != digest for name, digest in source_fingerprints.items())):
        raise RuntimeError("Frozen training/data/config sources changed during the run")
    selection = {"schema_version": 1, "status": "checkpoint_selected", "seed": chosen["seed"],
                 "stage": chosen["best_stage"], "epoch": chosen["best_epoch"], "global_epoch": chosen["best_global_epoch"],
                 "selection_metric": "validation_mean_time_ratio", "validation_summary": chosen["best_validation_time"],
                 "checkpoint_path": str((output / "selected.pt").resolve()), "checkpoint_sha256": _sha(output / "selected.pt"),
                 "training_manifest_sha256": dataset_manifest_hash, "config_sha256": _canonical_hash(config),
                 "tie_rule": "earliest_checkpoint_within_seed_then_first_configured_seed_on_equal_scores",
                 "test_evaluated": False}
    _write_json(output / "selection.json", selection)
    summary = {"status": "completed", "selected": selection, "seeds": results,
               "validation_reference_setup_seconds": validation_setup_seconds,
               "training_and_validation_wall_seconds": time.perf_counter() - started,
               "test_evaluated": False, "test_loaded": False}
    _write_json(output / "summary.json", summary)
    manifest.update(status="completed", selected=selection, validation_reference_setup_seconds=validation_setup_seconds,
                    artifacts_sha256={str(path.relative_to(output)): _sha(path) for path in sorted(output.rglob("*"))
                                      if path.is_file() and path.name != "manifest.json"})
    _write_json(output / "manifest.json", manifest)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/patch_nn_n6_v1.json"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    train(args.config, args.dataset, args.output)


if __name__ == "__main__":
    main()
