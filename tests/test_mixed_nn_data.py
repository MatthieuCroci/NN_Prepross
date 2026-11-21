"""Synthetic packed-cache and final-test-lock checks; no physics generation."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from warmstart.mixed_nn import data

ROOT = Path(__file__).resolve().parents[1]

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")

def fake_record(entry, config):
    n, count = entry["n"], 12 * entry["n"] - 9
    scale = .1 * (int(entry["id"].rsplit("h", 1)[1]) + 1)
    values = np.repeat((scale * np.diag([1., -1.]))[None], count, axis=0)
    geometry = [{"interval": [0, 0], "indices": list(range(count)), "offset": 0,
                 "shape": [count, 2, 2], "size": count * 4}]
    arrays = {"features": np.asarray(entry["features"], dtype=np.float64),
              "teacher_angles": np.full(n, .2), "teacher_reward": np.asarray(.1),
              "field_reward": np.asarray(.3), "shared_angles": np.full(n, .1),
              "shared_reward": np.asarray(.2), "target": np.zeros(count)}
    record = {**entry, **{k: v.tolist() for k, v in arrays.items() if k != "target"},
              "geometry": geometry, "geometry_sha256": data.canonical_hash(geometry),
              "operator_count": count * 4, "operator_payload_bytes": count * 32, "timings": {}}
    return record, arrays, [values]

class MixedDataTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/mixed_nn_v1.json").read_text())

    def prepare(self, temporary):
        config = copy.deepcopy(self.config)
        folder = Path(temporary) / "dataset"
        config.update(dataset_directory=str(folder), minimum_free_disk_bytes=0)
        path = Path(temporary) / "config.json"; write(path, config)
        design = data.make_design(config)
        subset = [design[0], design[1], design[64], design[72]]
        with patch.object(data, "make_design", return_value=subset), \
                patch.object(data, "prior_design_parameters", return_value=([], {})), \
                patch.object(data, "build_record", side_effect=fake_record) as builder:
            data.generate(path, workers=1)
            self.assertEqual([call.args[0]["split"] for call in builder.call_args_list], ["train", "train", "validation"])
        return folder, config, subset

    def test_design_exact_counts_determinism_and_reflected_prior_exclusion(self):
        design = data.make_design(self.config)
        self.assertEqual(design, data.make_design(self.config))
        self.assertEqual(len(design), 328)
        self.assertEqual({s: sum(r["split"] == s for r in design) for s in ("train", "validation", "test")},
                         {"train": 224, "validation": 40, "test": 64})
        for n in self.config["sizes"]:
            self.assertEqual({s: sum(r["n"] == n and r["split"] == s for r in design)
                              for s in ("train", "validation", "test")}, self.config["splits"][str(n)])
        keys = [min(tuple(r["features"]), (r["features"][0], *r["features"][:0:-1])) for r in design]
        self.assertEqual(len(set(keys)), len(design))
        old = copy.deepcopy(design[-1]["parameters"]); old["hz_sites"].reverse()
        with self.assertRaises(ArithmeticError):
            data.make_design(self.config, [old])

    def test_metadata_loader_never_opens_operator_payload_and_test_is_locked(self):
        with TemporaryDirectory() as temporary:
            folder, _, subset = self.prepare(temporary)
            original = np.load
            def guarded(path, *args, **kwargs):
                self.assertNotEqual(Path(path).name, "operators.npy")
                return original(path, *args, **kwargs)
            with patch.object(data.np, "load", side_effect=guarded):
                rows = data.load_split(folder, "train")
            self.assertEqual(len(rows), 2)
            self.assertTrue(all("operators" not in row for row in rows))
            store = data.CaseStore(folder)
            with self.assertRaises(PermissionError):
                store.get_case(subset[-1]["id"])
            with self.assertRaises(PermissionError):
                data.CaseStore(folder, allow_test=True)
            self.assertFalse((folder / "cache" / subset[-1]["id"]).exists())

    def test_readonly_memmap_lru_budget_eviction_and_retained_view_safety(self):
        with TemporaryDirectory() as temporary:
            folder, _, subset = self.prepare(temporary)
            payload = (12 * 6 - 9) * 4 * 8
            store = data.CaseStore(folder, cache_bytes=payload)
            first = store.get_case(subset[0]["id"])
            view = first["operators"][0]
            expected = view.copy()
            self.assertIsInstance(view, np.memmap)
            self.assertFalse(view.flags.writeable)
            self.assertTrue(view.flags.c_contiguous)
            with self.assertRaises(ValueError):
                view[0, 0, 0] = 99
            store.get_case(subset[1]["id"])
            self.assertEqual(store.diagnostics()["evictions"], 1)
            self.assertLessEqual(store.diagnostics()["cached_operator_bytes"], payload)
            np.testing.assert_array_equal(view, expected)
            store.close()
            np.testing.assert_array_equal(view, expected)
            # A changed evicted payload must be rejected upon reopening.
            path = folder / "cache" / subset[0]["id"] / "operators.npy"
            with path.open("ab") as handle:
                handle.write(b"changed")
            with self.assertRaises(ValueError):
                store.get_case(subset[0]["id"])

    def test_fixed_rbf_and_checkpoint_gate_preserve_training_manifest(self):
        with TemporaryDirectory() as temporary:
            folder, config, subset = self.prepare(temporary)
            before = data.sha(folder / "manifest.json")
            checkpoint = Path(temporary) / "checkpoint.pt"; checkpoint.write_bytes(b"synthetic checkpoint")
            selection_path = Path(temporary) / "selection.json"
            frozen = {"schema_version": 1, "status": "choices_frozen", "choices_frozen_before_test": True,
                      "checkpoint_path": str(checkpoint), "checkpoint_sha256": data.sha(checkpoint),
                      "rbf_choice": config["interpolation"], "rbf_choice_sha256": data.canonical_hash(config["interpolation"]),
                      "config_sha256": data.canonical_hash(config), "training_manifest_sha256": before}
            bad = copy.deepcopy(frozen); bad["rbf_choice"]["smoothing"] = .02
            bad["rbf_choice_sha256"] = data.canonical_hash(bad["rbf_choice"])
            write(selection_path, bad)
            with patch.object(data, "build_record") as builder:
                with self.assertRaises(ValueError):
                    data.generate_test(folder, selection_path, workers=1)
                builder.assert_not_called()
            write(selection_path, frozen)
            with patch.object(data, "build_record", side_effect=fake_record):
                data.generate_test(folder, selection_path, workers=1)
            self.assertEqual(data.sha(folder / "manifest.json"), before)
            self.assertEqual(data.load_split(folder, "test")[0]["id"], subset[-1]["id"])
            self.assertEqual(data.CaseStore(folder, allow_test=True).get_case(subset[-1]["id"])["n"], 6)
            checkpoint.write_bytes(b"changed weights")
            with self.assertRaises(ValueError):
                data.load_split(folder, "test")

if __name__ == "__main__":
    unittest.main()
