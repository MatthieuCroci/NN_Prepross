"""Cheap synthetic checks for immutable baseline-to-refined dataset assembly."""

from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.edge_bulk import generate_data as generator
from warmstart.edge_bulk import refine_data as assembler
from warmstart.edge_bulk.data import canonical_hash, load_split


def thread_pool(*, max_workers, mp_context):
    return ThreadPoolExecutor(max_workers=max_workers)


class RefinedAssemblyTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.base = json.loads((generator.ROOT / "configs/edge_bulk_n4_v1.json").read_text())
        self.base["dataset"] = "data/synthetic_base"
        self.base["data"]["field_pairs"] = {split: 1 for split in generator.SPLITS}
        self.base["data"]["beta_J_values"] = [.75, 1.5]
        self.config = copy.deepcopy(self.base)
        self.config.update(dataset="data/synthetic_refined", baseline_dataset=self.base["dataset"],
                           experiment="synthetic_refined", output_directory="runs/synthetic_refined",
                           refinement_policy=copy.deepcopy(assembler.POLICY))
        self.folder = self.root / self.config["dataset"]
        self.base_folder = self.root / self.base["dataset"]
        self.fingerprints = {name: hashlib.sha256(name.encode()).hexdigest()
                             for name in (*generator.SOURCE_NAMES, *assembler.NEW_SOURCES)}
        self.base_sources = {name: self.fingerprints[name] for name in generator.SOURCE_NAMES}
        self.extension_sources = {name: value for name, value in self.fingerprints.items()
                                  if name != assembler.NEW_SOURCES[1]}
        self.reject_ids = {"train_h000_b01", "test_h000_b00"}
        self.addCleanup(patch.stopall)
        patch.object(generator, "ROOT", self.root).start()
        patch.object(assembler, "ROOT", self.root).start()
        patch.object(generator, "source_hashes", return_value=self.base_sources).start()
        patch.object(assembler, "source_hashes", return_value=self.fingerprints).start()
        patch.object(generator, "ProcessPoolExecutor", side_effect=thread_pool).start()
        patch.object(assembler, "ProcessPoolExecutor", side_effect=thread_pool).start()
        with patch.object(generator, "solve_job", side_effect=self.base_job):
            with self.assertRaisesRegex(RuntimeError, "2 rejected records"):
                generator.generate(self.base)
        self.original_bytes = {p.name: p.read_bytes() for p in (self.base_folder / "records").glob("*.json")}
        self.original_manifest_bytes = (self.base_folder / "manifest.json").read_bytes()

    def base_job(self, item, config):
        rejected = item["id"] in self.reject_ids
        elapsed = 10.0 + item["parameters"]["beta_J"]
        return {**copy.deepcopy(item), "n": 4, "epsilon": .01,
                "status": "rejected" if rejected else "accepted",
                "rejection_reasons": ["Synthetic grid disagreement"] if rejected else [],
                "theta_star": [.3, .4], "t_star": elapsed,
                "shared_angle_reference": {"theta": .35, "t_epsilon": elapsed + 1},
                "shared_time": elapsed + 1, "diagnostic_marker": "preserve this field"}

    def refine_job(self, original, base_config, policy):
        self.assertEqual(base_config, self.base)
        self.assertEqual(policy, assembler.POLICY)
        self.assertEqual(original["status"], "rejected")
        result = copy.deepcopy(original)
        result.update(status="accepted", rejection_reasons=[], theta_star=[.31, .41],
                      t_star=original["t_star"] - .1)
        result["refinement_extension"] = {
            "base_record_snapshot": copy.deepcopy(original),
            "base_record_canonical_sha256": canonical_hash(original),
            "extension_config": copy.deepcopy(policy),
            "extension_config_sha256": canonical_hash(policy),
            "source_fingerprints": self.extension_sources,
        }
        return result

    def run_assembly(self):
        with patch.object(assembler, "refine_job", side_effect=self.refine_job) as job:
            result = assembler.assemble(self.config)
        return result, job.call_count

    def refresh_artifact_hashes(self):
        path = self.folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["artifacts_sha256"] = {
            str(p.relative_to(self.folder)): assembler.sha(p) for p in self.folder.rglob("*")
            if p.is_file() and p != path and not p.name.endswith(".tmp")}
        generator.write_json(path, manifest)

    def test_complete_assembly_refines_only_rejects_and_preserves_original_bytes(self):
        manifest, calls = self.run_assembly()
        self.assertEqual(calls, 2)
        self.assertEqual(manifest["status"], "ready")
        self.assertEqual((manifest["carried_accepted_count"], manifest["refined_rejected_count"]), (4, 2))
        self.assertEqual((self.base_folder / "manifest.json").read_bytes(), self.original_manifest_bytes)
        self.assertEqual((self.folder / "baseline_manifest.json").read_bytes(), self.original_manifest_bytes)
        for name, payload in self.original_bytes.items():
            self.assertEqual((self.base_folder / "records" / name).read_bytes(), payload)
            self.assertEqual((self.folder / "baseline_records" / name).read_bytes(), payload)
            original = json.loads(payload)
            final = json.loads((self.folder / "records" / name).read_text())
            if original["status"] == "accepted":
                self.assertEqual(np.asarray(final["theta_star"], dtype="f8").tobytes(),
                                 np.asarray(original["theta_star"], dtype="f8").tobytes())
                self.assertEqual(np.asarray(final["t_star"], dtype="f8").tobytes(),
                                 np.asarray(original["t_star"], dtype="f8").tobytes())
                self.assertEqual(assembler._unstamp(final, original), original)
            self.assertEqual(final["config_sha256"], canonical_hash(self.config))
        self.assertTrue(assembler.audit_refined_dataset(self.folder)["assembly_provenance_passed"])
        self.assertEqual(load_split(self.folder, "train")["theta"].shape, (2, 2))

    def test_ready_resume_does_not_recompute_or_rewrite_manifest(self):
        self.run_assembly()
        before = (self.folder / "manifest.json").read_bytes()
        with patch.object(assembler, "refine_job", side_effect=AssertionError("must not recompute")):
            assembler.assemble(self.config)
        self.assertEqual((self.folder / "manifest.json").read_bytes(), before)

    def test_refinement_failure_blocks_every_ready_array_export(self):
        def reject(original, base, policy):
            result = self.refine_job(original, base, policy)
            result.update(status="rejected", rejection_reasons=["Still disagree"])
            return result
        with patch.object(assembler, "refine_job", side_effect=reject):
            with self.assertRaisesRegex(RuntimeError, "2 unresolved rejected"):
                assembler.assemble(self.config)
        self.assertFalse((self.folder / "train.npz").exists())
        self.assertFalse((self.folder / "instances.jsonl").exists())
        self.assertEqual(json.loads((self.folder / "manifest.json").read_text())["status"], "needs_review")

    def test_baseline_must_finish_and_contain_all_records(self):
        path = self.base_folder / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["status"] = "generating"
        generator.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "must finish"):
            assembler.assemble(self.config)
        self.assertFalse(self.folder.exists())
        path.write_bytes(self.original_manifest_bytes)
        (self.base_folder / "records" / "train_h000_b00.json").unlink()
        with self.assertRaisesRegex(ValueError, "every scheduled record"):
            assembler.assemble(self.config)

    def test_physics_design_tolerance_and_training_changes_are_rejected(self):
        for section, key, value in [("physics", "trace_distance_epsilon", .02),
                                    ("teacher", "time_agreement_tolerance_times_max_one_t", .01),
                                    ("training", "learning_rate", .02),
                                    ("data", "beta_J_values", [.75, 1.25])]:
            with self.subTest(section=section):
                config = copy.deepcopy(self.config)
                config[section][key] = value
                with self.assertRaisesRegex(ValueError, "must preserve"):
                    assembler.assemble(config)
        config = copy.deepcopy(self.config)
        config["seed"] += 1
        with self.assertRaisesRegex(ValueError, "must preserve"):
            assembler.assemble(config)

    def test_baseline_source_drift_is_rejected(self):
        modified = dict(self.fingerprints)
        modified[generator.SOURCE_NAMES[0]] = "0" * 64
        with patch.object(assembler, "source_hashes", return_value=modified):
            with self.assertRaisesRegex(ValueError, "Frozen baseline source changed"):
                assembler.assemble(self.config)

    def test_precomputed_matching_extension_is_reused(self):
        original = json.loads(self.original_bytes["train_h000_b01.json"])
        path = self.root / "staged.json"
        generator.write_json(path, self.refine_job(original, self.base, assembler.POLICY))
        with patch.object(assembler, "refine_job", side_effect=self.refine_job) as job:
            assembler.assemble(self.config, precomputed_records=[path])
        self.assertEqual(job.call_count, 1)
        self.assertTrue(assembler.audit_refined_dataset(self.folder)["passed"])

    def test_mismatched_precomputed_extension_is_rejected(self):
        original = json.loads(self.original_bytes["train_h000_b01.json"])
        record = self.refine_job(original, self.base, assembler.POLICY)
        record["refinement_extension"]["base_record_canonical_sha256"] = "0" * 64
        path = self.root / "staged.json"
        generator.write_json(path, record)
        with patch.object(assembler, "refine_job", side_effect=AssertionError("must not run")):
            with self.assertRaisesRegex(ValueError, "canonical hash mismatch"):
                assembler.assemble(self.config, precomputed_records=[path])

    def test_origin_audit_detects_changed_accepted_label_even_with_new_artifact_hashes(self):
        self.run_assembly()
        records = [json.loads(line) for line in (self.folder / "instances.jsonl").read_text().splitlines()]
        record = next(r for r in records if r["id"] == "train_h000_b00")
        record["theta_star"][0] += .01
        generator.write_json(self.folder / "records" / (record["id"] + ".json"), record)
        generator.pack_records(self.folder, records)
        self.refresh_artifact_hashes()
        with self.assertRaisesRegex(ValueError, "accepted baseline calculation was changed"):
            assembler.audit_refined_dataset(self.folder)

    def test_preserved_raw_byte_tampering_is_detected_after_artifact_rehash(self):
        self.run_assembly()
        path = self.folder / "baseline_records/train_h000_b00.json"
        path.write_bytes(path.read_bytes() + b" ")
        self.refresh_artifact_hashes()
        with self.assertRaisesRegex(ValueError, "Preserved baseline record hash mismatch"):
            assembler.audit_refined_dataset(self.folder)

    def test_resume_rejects_changed_assembly_sources(self):
        self.run_assembly()
        changed = dict(self.fingerprints)
        changed[assembler.NEW_SOURCES[1]] = "0" * 64
        with patch.object(assembler, "source_hashes", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Existing assembly differs in source_fingerprints"):
                assembler.assemble(self.config)


if __name__ == "__main__":
    unittest.main()
