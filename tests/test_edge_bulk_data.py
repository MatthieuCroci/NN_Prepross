"""Synthetic contract, provenance, grouped-split and resumable-export tests."""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.edge_bulk.data import (FEATURE_NAMES, TARGET_NAMES, SPLITS, audit_dataset,
                                      canonical_hash, load_split, normalize_features)
from warmstart.edge_bulk import generate_data as generator


def example_config():
    return {
        "schema_version": 1, "seed": 2026111304, "dataset": "data/synthetic_n4",
        "physics": {
            "family": "uniform_nearest_neighbor_mixed_field_ising", "boundary": "open",
            "coupling_J": 1, "training_n": 4, "sampler": "gaussian_kms_v1",
            "proposal_normalization": "local_xyz_over_sqrt_3n",
            "filter_fhat": "exp(-beta_omega/4-(beta_omega)^2/8)", "trace_distance_epsilon": .01,
        },
        "control": {"ansatz": "edge_bulk_Ry_n4", "initial_state": "all_zero_pure_product",
                    "output_names": list(TARGET_NAMES), "site_angle_indices": [0, 1, 1, 0],
                    "output_dimension": 2},
        "input_bounds": {"hx_over_J": [.2, 1.], "hz_over_J": [.1, .3], "beta_J": [.75, 1.5]},
        "teacher": {"objective": "actual_trace_distance_hitting_time"},
        "data": {"field_pairs": {name: 1 for name in SPLITS}, "beta_J_values": [.75, 1.5],
                 "split_group": ["hx_over_J", "hz_over_J"]},
    }


def fake_teacher_job(item, config):
    elapsed = 10.0 + item["parameters"]["beta_J"]
    return {**copy.deepcopy(item), "status": "accepted", "n": 4, "epsilon": .01,
            "theta_star": [.3, .4], "t_star": elapsed, "rejection_reasons": [],
            "shared_angle_reference": {"theta": .35, "t_epsilon": elapsed + 1},
            "shared_time": elapsed + 1}


def thread_executor(*, max_workers, mp_context):
    """Keep the integration tests cheap: only synthetic teacher jobs use threads."""
    return ThreadPoolExecutor(max_workers=max_workers)


class EdgeBulkDataTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.config = example_config()
        self.design = generator.make_design(self.config)
        self.records = [fake_teacher_job(item, self.config) for item in self.design]
        for record in self.records:
            record["config_sha256"] = canonical_hash(self.config)
        self.manifest = {
            "schema_version": 1, "status": "ready", "features": list(FEATURE_NAMES),
            "targets": list(TARGET_NAMES), "config": self.config,
            "config_sha256": canonical_hash(self.config),
            "design_sha256": canonical_hash(self.design),
            "source_fingerprints": {"synthetic_teacher.py": "a" * 64},
            "counts": {name: 2 for name in SPLITS},
            "splits": {name: f"{name}.npz" for name in SPLITS},
            "split_group_constraint": "all temperatures stay with the Hamiltonian field pair",
        }
        (self.directory / "design.json").write_text(json.dumps(self.design))
        (self.directory / "rejected.jsonl").write_text("")
        generator.pack_records(self.directory, self.records)
        self.refresh_manifest()

    def refresh_manifest(self):
        self.manifest["config_sha256"] = canonical_hash(self.config)
        self.manifest["artifacts_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.directory.iterdir() if path.is_file() and path.name != "manifest.json"
        }
        self.save_manifest()

    def save_manifest(self):
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))

    def change_archive(self, split, transform, *, refresh_hash=True):
        path = self.directory / f"{split}.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        transform(arrays)
        np.savez_compressed(path, **arrays)
        if refresh_hash:
            self.refresh_manifest()

    def save_records(self):
        (self.directory / "instances.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.records))
        self.refresh_manifest()

    def test_valid_two_angle_load_and_numerical_audit(self):
        arrays = load_split(self.directory, "train")
        self.assertEqual(arrays["theta"].shape, (2, 2))
        self.assertEqual(arrays["shared_time"].shape, (2,))
        self.assertEqual(arrays["theta"].dtype, np.float64)
        self.assertEqual(arrays["id"].dtype.kind, "U")
        result = audit_dataset(self.directory)
        self.assertTrue(result["passed"])
        self.assertEqual(result["total_instances"], 6)
        self.assertEqual(result["group_counts"], {name: 1 for name in SPLITS})
        self.assertEqual(result["targets"], ["theta_edge", "theta_bulk"])

    def test_normalization_uses_fixed_domain(self):
        np.testing.assert_allclose(
            normalize_features([[.2, .1, .75], [.6, .2, 1.125], [1, .3, 1.5]], self.config["input_bounds"]),
            [[-1, -1, -1], [0, 0, 0], [1, 1, 1]], atol=5e-16)
        for bad in ([.1, .2, 1], [.3, .2, np.nan], [.3, .2], [.3j, .2, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_features(bad, self.config["input_bounds"])

    def test_pending_can_be_audited_but_not_loaded(self):
        self.manifest["status"] = "generated_pending_audit"
        self.save_manifest()
        self.assertTrue(audit_dataset(self.directory)["passed"])
        with self.assertRaisesRegex(ValueError, "status"):
            load_split(self.directory, "train")

    def test_two_target_shape_dtype_and_angles_enforced(self):
        original = load_split(self.directory, "train")["theta"]
        for value, message in ((original[:, 0], "shape"), (original.astype(np.float32), "float64"),
                               (np.full((2, 2), np.pi), "pi"), (np.full((2, 2), np.nan), "finite")):
            with self.subTest(message=message):
                self.change_archive("train", lambda arrays: arrays.update(theta=value))
                with self.assertRaisesRegex(ValueError, message):
                    load_split(self.directory, "train")

    def test_shared_time_positive_and_object_arrays_rejected(self):
        self.change_archive("train", lambda arrays: arrays.update(shared_time=np.zeros(2)))
        with self.assertRaisesRegex(ValueError, "positive"):
            load_split(self.directory, "train")
        generator.pack_records(self.directory, self.records)
        self.refresh_manifest()
        self.change_archive("train", lambda arrays: arrays.update(id=arrays["id"].astype(object)))
        with self.assertRaisesRegex(ValueError, "pickle"):
            load_split(self.directory, "train")

    def test_artifact_byte_mismatch_is_detected(self):
        self.change_archive("train", lambda arrays: arrays["theta"].__setitem__((0, 1), .9), refresh_hash=False)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_split(self.directory, "train")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            audit_dataset(self.directory)

    def test_ready_requires_hashes_and_config_provenance(self):
        del self.manifest["artifacts_sha256"]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "artifact hashes"):
            load_split(self.directory, "train")
        self.refresh_manifest()
        self.manifest["config_sha256"] = "0" * 64
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "canonical configuration"):
            audit_dataset(self.directory)

    def test_swapped_target_order_is_rejected(self):
        self.manifest["targets"] = ["theta_bulk", "theta_edge"]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "target order"):
            load_split(self.directory, "train")

    def test_exact_record_labels_and_shared_reference_match_arrays(self):
        for key in ("theta_star", "t_star", "shared_angle_reference"):
            with self.subTest(key=key):
                original = copy.deepcopy(self.records[0])
                if key == "theta_star":
                    self.records[0][key][1] += .01
                elif key == "t_star":
                    self.records[0][key] += .01
                else:
                    self.records[0][key]["t_epsilon"] += .01
                    self.records[0]["shared_time"] += .01
                self.save_records()
                with self.assertRaisesRegex(ValueError, "does not match"):
                    audit_dataset(self.directory)
                self.records[0] = original
        self.records[0]["shared_time"] += .01
        self.save_records()
        with self.assertRaisesRegex(ValueError, "alias disagrees"):
            audit_dataset(self.directory)

    def test_group_and_physical_field_leakage_rejected(self):
        training = load_split(self.directory, "train")
        self.change_archive("validation", lambda arrays: arrays.update(group_id=training["group_id"].copy()))
        with self.assertRaisesRegex(ValueError, "group leakage"):
            audit_dataset(self.directory)
        generator.pack_records(self.directory, self.records)
        self.refresh_manifest()
        def duplicate_field(arrays):
            arrays["features"][:, :2] = training["features"][:, :2]
            arrays["features"][:, 2] = [1., 1.25]
        self.change_archive("validation", duplicate_field)
        with self.assertRaisesRegex(ValueError, "field-pair leakage"):
            audit_dataset(self.directory)

    def test_missing_temperature_or_record_is_rejected(self):
        self.change_archive("train", lambda arrays: arrays["features"].__setitem__((1, 2), 1.25))
        with self.assertRaisesRegex(ValueError, "temperature"):
            audit_dataset(self.directory)
        generator.pack_records(self.directory, self.records)
        self.records.pop()
        self.save_records()
        with self.assertRaisesRegex(ValueError, "all archive rows"):
            audit_dataset(self.directory)

    def test_rejected_records_never_export_or_pass_audit(self):
        self.records[0]["status"] = "rejected"
        with self.assertRaisesRegex(ValueError, "Rejected records"):
            generator.pack_records(self.directory, self.records)
        self.save_records()
        with self.assertRaisesRegex(ValueError, "non-accepted"):
            audit_dataset(self.directory)

    def test_full_design_is_reproducible_grouped_and_latin_hypercube(self):
        config = example_config()
        config["data"]["field_pairs"] = {"train": 64, "validation": 16, "test": 16}
        config["data"]["beta_J_values"] = [.75, 1., 1.25, 1.5]
        design = generator.make_design(config)
        self.assertEqual(design, generator.make_design(config))
        self.assertEqual(len(design), 384)
        groups = {}
        for row in design:
            groups.setdefault(row["group_id"], []).append(row)
        self.assertEqual(len(groups), 96)
        pairs = []
        for rows in groups.values():
            self.assertEqual(len({row["split"] for row in rows}), 1)
            self.assertEqual(sorted(row["parameters"]["beta_J"] for row in rows), [.75, 1., 1.25, 1.5])
            pairs.append([rows[0]["parameters"][name] for name in FEATURE_NAMES[:2]])
        normalized = (np.asarray(pairs) - [.2, .1]) / [.8, .2]
        for axis in range(2):
            self.assertEqual(set(np.floor(normalized[:, axis] * 96).astype(int)), set(range(96)))
        config["seed"] += 1
        self.assertNotEqual(design, generator.make_design(config))


class EdgeBulkGeneratorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = example_config()
        self.folder = self.root / self.config["dataset"]
        self.addCleanup(patch.stopall)
        patch.object(generator, "ROOT", self.root).start()
        patch.object(generator, "source_hashes", return_value={"synthetic.py": "a" * 64}).start()
        patch.object(generator, "ProcessPoolExecutor", side_effect=thread_executor).start()

    def test_full_export_ready_resume_and_source_guard(self):
        with patch.object(generator, "solve_job", side_effect=fake_teacher_job) as job:
            manifest = generator.generate(self.config, workers=2)
            self.assertEqual(job.call_count, 6)
        self.assertEqual(manifest["status"], "ready")
        self.assertEqual(load_split(self.folder, "train")["theta"].shape, (2, 2))
        original = (self.folder / "manifest.json").read_bytes()
        with patch.object(generator, "solve_job", side_effect=AssertionError("ready cache must not rerun")):
            generator.generate(self.config, workers=2)
        self.assertEqual(original, (self.folder / "manifest.json").read_bytes())
        with patch.object(generator, "source_hashes", return_value={"synthetic.py": "b" * 64}):
            with self.assertRaisesRegex(ValueError, "different source_fingerprints"):
                generator.generate(self.config)

    def test_rejection_blocks_export_and_explicit_retry_preserves_history(self):
        def reject_one(item, config):
            record = fake_teacher_job(item, config)
            if item["id"] == "train_h000_b00":
                record.update(status="rejected", rejection_reasons=["synthetic failure"])
            return record
        with patch.object(generator, "solve_job", side_effect=reject_one):
            with self.assertRaisesRegex(RuntimeError, "1 rejected records"):
                generator.generate(self.config, workers=2)
        self.assertFalse((self.folder / "train.npz").exists())
        self.assertEqual(json.loads((self.folder / "manifest.json").read_text())["status"], "needs_review")
        with patch.object(generator, "solve_job", side_effect=fake_teacher_job) as job:
            generator.generate(self.config, workers=2, retry_rejected=True)
            self.assertEqual(job.call_count, 1)
        self.assertTrue(audit_dataset(self.folder)["passed"])
        attempts = list((self.folder / "prior_rejected_attempts").glob("*.json"))
        self.assertEqual(len(attempts), 1)
        self.assertEqual(json.loads(attempts[0].read_text())["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
