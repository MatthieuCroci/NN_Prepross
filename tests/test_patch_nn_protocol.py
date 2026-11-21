"""Synthetic data provenance and locked-test checks; no test physics runs."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.patch_nn import data


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def fake_record(entry, config):
    geometry = [{"interval": [0, 5], "indices": [0]}]
    angles = np.arctan2(entry["features"][0], entry["features"][1:])
    arrays = {"features": np.asarray(entry["features"]), "teacher_angles": angles,
              "target": np.array([.25]), "teacher_reward": np.asarray(.3),
              "field_reward": np.asarray(.6), "op_0": np.eye(64)[None]}
    record = {**entry, "teacher_angles": angles.tolist(), "teacher_reward": .3, "field_reward": .6,
              "geometry_sha256": data.canonical_hash(geometry)}
    return record, arrays, geometry


class PatchNNProtocolTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/patch_nn_n6_v1.json").read_text())

    def test_fixed_design_deterministic_and_disjoint_under_reflection(self):
        design = data.make_design(self.config)
        self.assertEqual(design, data.make_design(self.config))
        self.assertEqual({split: sum(row["split"] == split for row in design)
                          for split in ("train", "validation", "test")},
                         {"train": 512, "validation": 64, "test": 64})
        self.assertEqual(len({row["id"] for row in design}), 640)
        canonical = {min(tuple(row["features"]), (row["features"][0], *row["features"][:0:-1]))
                     for row in design}
        self.assertEqual(len(canonical), 640)
        features = np.asarray([row["features"] for row in design])
        self.assertTrue(np.all((features[:, 0] >= .2) & (features[:, 0] <= 1.)))
        self.assertTrue(np.all((features[:, 1:] >= .1) & (features[:, 1:] <= .3)))
        mirrored = copy.deepcopy(design[0]["parameters"])
        mirrored["hz_sites"] = mirrored["hz_sites"][::-1]
        with self.assertRaises(ArithmeticError):
            data.make_design(self.config, prior_parameters=[mirrored])

    def prepare(self, temporary):
        folder = Path(temporary) / "dataset"
        config = copy.deepcopy(self.config)
        config["dataset_directory"] = str(folder)
        config_path = Path(temporary) / "config.json"
        write(config_path, config)
        full = data.make_design(config)
        # Small synthetic filesystem fixture; the actual design test above
        # separately verifies the production 512/64/64 design.
        subset = [full[0], full[512], full[576]]
        with patch.object(data, "source_hashes", return_value={"fixture_source": "fixed"}), \
                patch.object(data, "prior_design_parameters", return_value=([], {})), \
                patch.object(data, "make_design", return_value=subset), \
                patch.object(data, "build_record", side_effect=fake_record) as builder:
            manifest = data.generate(config_path)
            self.assertEqual([call.args[0]["split"] for call in builder.call_args_list], ["train", "validation"])
        return folder, manifest, config

    def test_generation_excludes_test_physics_and_loader_remains_locked(self):
        with TemporaryDirectory() as temporary:
            folder, manifest, _ = self.prepare(temporary)
            self.assertEqual(manifest["status"], "train_validation_ready")
            self.assertFalse(manifest["test_physics_generated"])
            self.assertFalse((folder / "test.npz").exists())
            self.assertFalse(any("test_" in path.name for path in (folder / "cache").iterdir()))
            for split in ("train", "validation"):
                loaded = data.load_split(folder, split)
                self.assertEqual(loaded["features"].shape, (1, 7))
                self.assertEqual(loaded["teacher_angles"].shape, (1, 6))
                self.assertEqual(loaded["operators"][0].shape, (1, 1, 64, 64))
            with self.assertRaises(PermissionError):
                data.load_split(folder, "test")

    def test_cache_tampering_and_cross_split_identity_are_rejected(self):
        with TemporaryDirectory() as temporary:
            folder, manifest, _ = self.prepare(temporary)
            metadata_path = folder / "cache/train_h000.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["split"] = "validation"
            write(metadata_path, metadata)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                data.load_split(folder, "train")
            # Even if a fixture's outer hash is recomputed, semantic split
            # consistency must independently prevent mixing datasets.
            manifest["artifacts_sha256"]["cache/train_h000.json"] = data.sha(metadata_path)
            write(folder / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "ID/split/geometry"):
                data.load_split(folder, "train")

    def frozen_choice(self, folder, temporary):
        checkpoint = Path(temporary) / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic immutable checkpoint: no deserialization")
        base = json.loads((folder / "manifest.json").read_text())
        choice = {"kernel": "linear", "smoothing": .0001}
        return {"schema_version": 1, "status": "choices_frozen", "choices_frozen_before_test": True,
                "checkpoint_path": str(checkpoint), "checkpoint_sha256": data.sha(checkpoint),
                "rbf_choice": choice, "rbf_choice_sha256": data.canonical_hash(choice),
                "config_sha256": base["config_sha256"],
                "training_manifest_sha256": data.sha(folder / "manifest.json")}

    def test_unlock_requires_actual_checkpoint_and_baseline_hashes(self):
        with TemporaryDirectory() as temporary:
            folder, _, _ = self.prepare(temporary)
            selection_path = Path(temporary) / "selection.json"
            write(selection_path, {"choices_frozen_before_test": True})
            with patch.object(data, "build_record") as builder:
                with self.assertRaises(PermissionError):
                    data.generate_test(folder, selection_path)
                builder.assert_not_called()
            for field in ("checkpoint_sha256", "rbf_choice_sha256", "config_sha256", "training_manifest_sha256"):
                choice = self.frozen_choice(folder, temporary)
                choice[field] = "wrong"
                write(selection_path, choice)
                with patch.object(data, "source_hashes", return_value={"fixture_source": "fixed"}), \
                        patch.object(data, "build_record") as builder:
                    with self.assertRaises(ValueError):
                        data.generate_test(folder, selection_path)
                    builder.assert_not_called()

    def test_unlock_preserves_training_and_binds_later_load_to_frozen_choice(self):
        with TemporaryDirectory() as temporary:
            folder, _, _ = self.prepare(temporary)
            before = data.sha(folder / "manifest.json")
            selection_path = Path(temporary) / "selection.json"
            choice = self.frozen_choice(folder, temporary)
            write(selection_path, choice)
            with patch.object(data, "source_hashes", return_value={"fixture_source": "fixed"}), \
                    patch.object(data, "build_record", side_effect=fake_record) as builder:
                data.generate_test(folder, selection_path)
                self.assertEqual([call.args[0]["split"] for call in builder.call_args_list], ["test"])
            self.assertEqual(before, data.sha(folder / "manifest.json"))
            self.assertEqual(data.load_split(folder, "test")["ids"].tolist(), ["test_h000"])
            choice["rbf_choice"]["smoothing"] = .01
            write(selection_path, choice)
            with self.assertRaisesRegex(ValueError, "frozen selection"):
                data.load_split(folder, "test")


if __name__ == "__main__":
    unittest.main()
