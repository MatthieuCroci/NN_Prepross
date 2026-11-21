"""Dataset contract and leakage checks using tiny synthetic archives."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from warmstart.data import audit_dataset, load_split, normalize_features


BOUNDS = {"hx_over_J": [0.2, 1.0], "hz_over_J": [0.1, 0.3], "beta_J": [0.75, 1.5]}
SPLITS = ("train", "validation", "test")


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.config = {
            "input_bounds": BOUNDS,
            "data": {"field_pairs": {split: 1 for split in SPLITS}, "beta_J_values": [0.75, 1.5]},
        }
        self.manifest = {
            "schema_version": 1, "status": "ready",
            "features": ["hx_over_J", "hz_over_J", "beta_J"],
            "counts": {split: 2 for split in SPLITS},
            "splits": {split: f"{split}.npz" for split in SPLITS},
            "config": self.config, "source_fingerprints": {"teacher.py": "a" * 64},
            "split_group_constraint": ["hx_over_J", "hz_over_J"],
        }
        self.arrays = {}
        for index, split in enumerate(SPLITS):
            self.arrays[split] = {
                "features": np.array([[0.3 + 0.2 * index, 0.2, beta] for beta in (0.75, 1.5)], dtype=np.float64),
                "theta": np.array([-np.pi, 0.5], dtype=np.float64),
                "teacher_time": np.array([10.0, 20.0], dtype=np.float64),
                "id": np.array([f"{split}-0", f"{split}-1"]),
                "group_id": np.array([f"group-{split}"] * 2),
            }
        self.write_all()

    def write_manifest(self):
        canonical = json.dumps(self.config, sort_keys=True, separators=(",", ":")).encode()
        self.manifest["config_sha256"] = hashlib.sha256(canonical).hexdigest()
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))

    def write_arrays(self):
        for split, arrays in self.arrays.items():
            np.savez(self.directory / f"{split}.npz", **arrays)

    def write_records(self):
        records = []
        for split, arrays in self.arrays.items():
            records.extend({"id": instance_id, "group_id": group_id, "split": split, "status": "accepted"}
                           for instance_id, group_id in zip(arrays["id"].tolist(), arrays["group_id"].tolist()))
        (self.directory / "instances.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))

    def write_all(self):
        self.write_manifest()
        self.write_arrays()
        self.write_records()

    def write_numeric_records(self):
        self.write_records()
        path = self.directory / "instances.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for record in records:
            batch = self.arrays[record["split"]]
            index = batch["id"].tolist().index(record["id"])
            record["parameters"] = dict(zip(self.manifest["features"], batch["features"][index].tolist()))
            record["theta_star"] = float(batch["theta"][index])
            record["t_star"] = float(batch["teacher_time"][index])
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        return records

    def add_artifact_fingerprints(self):
        filenames = [f"{split}.npz" for split in SPLITS] + ["instances.jsonl"]
        self.manifest["artifacts_sha256"] = {
            name: hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
            for name in filenames
        }
        self.write_manifest()

    def test_valid_load_and_audit(self):
        loaded = load_split(self.directory, "train")
        self.assertEqual(loaded["features"].dtype, np.dtype("float64"))
        self.assertEqual(loaded["id"].dtype.kind, "U")
        assert_allclose(loaded["features"], self.arrays["train"]["features"])
        summary = audit_dataset(self.directory)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["total_instances"], 6)
        self.assertEqual(summary["group_counts"], {split: 1 for split in SPLITS})

    def test_normalize_uses_fixed_physical_bounds(self):
        features = np.array([[0.2, 0.1, 0.75], [0.6, 0.2, 1.125], [1.0, 0.3, 1.5]])
        assert_allclose(normalize_features(features, BOUNDS), [[-1] * 3, [0] * 3, [1] * 3], atol=3e-16)
        assert_allclose(normalize_features(features[1], BOUNDS), [0, 0, 0], atol=3e-16)
        self.assertEqual(normalize_features(features, BOUNDS).dtype, np.dtype("float64"))

    def test_pending_manifest_can_be_audited_but_not_loaded(self):
        self.manifest["status"] = "generated_pending_audit"
        self.write_manifest()
        self.assertTrue(audit_dataset(self.directory)["passed"])
        with self.assertRaisesRegex(ValueError, "status"):
            load_split(self.directory, "train")

    def test_group_id_leakage_rejected(self):
        self.arrays["validation"]["group_id"] = self.arrays["train"]["group_id"].copy()
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "group leakage"):
            audit_dataset(self.directory)

    def test_field_pair_leakage_detected_despite_different_ids(self):
        self.arrays["validation"]["features"][:, :2] = self.arrays["train"]["features"][:, :2]
        self.arrays["validation"]["features"][:, 2] = [1.0, 1.25]
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "field-pair leakage"):
            audit_dataset(self.directory)

    def test_duplicate_full_features_rejected(self):
        self.arrays["validation"]["features"] = self.arrays["train"]["features"].copy()
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "duplicate physical feature"):
            audit_dataset(self.directory)

    def test_group_requires_one_field_pair(self):
        self.arrays["train"]["features"][1, 0] = 0.4
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "different field pairs"):
            audit_dataset(self.directory)

    def test_duplicate_ids_across_splits_rejected(self):
        self.arrays["validation"]["id"] = self.arrays["train"]["id"].copy()
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "duplicate instance ID"):
            audit_dataset(self.directory)

    def test_invalid_angles_and_times_rejected(self):
        for key, value, expression in (
            ("theta", np.pi, "\\[-pi, pi\\)"),
            ("theta", -np.pi - 0.01, "\\[-pi, pi\\)"),
            ("theta", np.nan, "finite"),
            ("teacher_time", 0.0, "positive"),
            ("teacher_time", np.inf, "finite"),
        ):
            with self.subTest(key=key, value=value):
                original = self.arrays["train"][key].copy()
                self.arrays["train"][key][0] = value
                self.write_arrays()
                with self.assertRaisesRegex(ValueError, expression):
                    load_split(self.directory, "train")
                self.arrays["train"][key] = original

    def test_wrong_shape_and_dtype_rejected(self):
        original = self.arrays["train"]["features"].copy()
        for replacement, expression in ((original[:, :2], "shape"), (original.astype(np.float32), "float64")):
            with self.subTest(expression=expression):
                self.arrays["train"]["features"] = replacement
                self.write_arrays()
                with self.assertRaisesRegex(ValueError, expression):
                    load_split(self.directory, "train")

    def test_nonfinite_and_out_of_bounds_features_rejected(self):
        for value, expression in ((np.nan, "finite"), (1.1, "bounds")):
            with self.subTest(value=value):
                self.arrays["train"]["features"][0, 0] = value
                self.write_arrays()
                with self.assertRaisesRegex(ValueError, expression):
                    load_split(self.directory, "train")

    def test_object_array_cannot_be_loaded(self):
        self.arrays["train"]["id"] = self.arrays["train"]["id"].astype(object)
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "pickle"):
            load_split(self.directory, "train")

    def test_counts_and_generation_plan_detect_missing_examples(self):
        self.manifest["counts"]["train"] = 1
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "shape"):
            load_split(self.directory, "train")
        self.arrays["train"] = {key: value[:1] for key, value in self.arrays["train"].items()}
        self.write_arrays()
        self.write_records()
        with self.assertRaisesRegex(ValueError, "generation plan"):
            audit_dataset(self.directory)

    def test_missing_temperature_detected(self):
        self.arrays["train"]["features"][1, 2] = 1.25
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "temperature"):
            audit_dataset(self.directory)

    def test_jsonl_index_must_match_arrays(self):
        path = self.directory / "instances.jsonl"
        records = path.read_text().splitlines()
        path.write_text("\n".join(records[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "records do not match"):
            audit_dataset(self.directory)

    def test_unaccepted_or_rejected_instances_fail_audit(self):
        path = self.directory / "instances.jsonl"
        path.write_text(path.read_text().replace('"accepted"', '"rejected"', 1))
        with self.assertRaisesRegex(ValueError, "non-accepted"):
            audit_dataset(self.directory)
        self.write_records()
        (self.directory / "rejected.jsonl").write_text('{"id":"failed-example"}\n')
        with self.assertRaisesRegex(ValueError, "unresolved rejected"):
            audit_dataset(self.directory)

    def test_fingerprint_mismatch_rejected(self):
        self.manifest["config_sha256"] = "0" * 64
        (self.directory / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_split(self.directory, "train")

    def test_numeric_records_and_artifact_fingerprints_pass(self):
        self.write_numeric_records()
        self.add_artifact_fingerprints()
        self.assertTrue(audit_dataset(self.directory)["passed"])

    def test_jsonl_numeric_mismatches_rejected(self):
        for key, expression in (("parameters", "numeric features"), ("theta_star", "theta_star"), ("t_star", "t_star")):
            with self.subTest(key=key):
                records = self.write_numeric_records()
                if key == "parameters":
                    records[0][key]["hx_over_J"] += 0.01
                else:
                    records[0][key] += 0.01
                (self.directory / "instances.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
                with self.assertRaisesRegex(ValueError, expression + ".*do(es)? not match"):
                    audit_dataset(self.directory)

    def test_jsonl_partial_or_nonfinite_numeric_fields_rejected(self):
        for omitted in ("parameters", "theta_star", "t_star"):
            with self.subTest(omitted=omitted):
                records = self.write_numeric_records()
                del records[0][omitted]
                (self.directory / "instances.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
                with self.assertRaisesRegex(ValueError, "supplied together"):
                    audit_dataset(self.directory)
        records = self.write_numeric_records()
        records[0]["theta_star"] = float("nan")
        (self.directory / "instances.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
        with self.assertRaisesRegex(ValueError, "finite numeric scalars"):
            audit_dataset(self.directory)

    def test_artifact_fingerprint_detects_archive_changes(self):
        self.add_artifact_fingerprints()
        self.arrays["train"]["theta"][0] += 0.01
        self.write_arrays()
        with self.assertRaisesRegex(ValueError, "artifact SHA-256 mismatch"):
            audit_dataset(self.directory)

    def test_artifact_fingerprint_detects_jsonl_byte_changes(self):
        self.add_artifact_fingerprints()
        path = self.directory / "instances.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "artifact SHA-256 mismatch: instances.jsonl"):
            audit_dataset(self.directory)

    def test_artifact_fingerprints_require_all_data_files(self):
        self.add_artifact_fingerprints()
        del self.manifest["artifacts_sha256"]["test.npz"]
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "all split archives"):
            audit_dataset(self.directory)

    def test_invalid_normalization_input_rejected(self):
        for features in (np.array([1.0, 2.0]), np.array([0.3, 0.2, np.inf]), np.array([0.3, 0.2, 2.0])):
            with self.subTest(features=features), self.assertRaises(ValueError):
                normalize_features(features, BOUNDS)
        bad_bounds = dict(BOUNDS, hx_over_J=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "upper input bound"):
            normalize_features(np.array([0.3, 0.2, 1.0]), bad_bounds)


if __name__ == "__main__":
    unittest.main()
