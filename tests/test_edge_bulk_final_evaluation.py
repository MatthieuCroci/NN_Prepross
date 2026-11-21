"""Synthetic final-evaluation boundaries; never access reserved examples."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from warmstart.edge_bulk import benchmark_test as benchmark
from warmstart.comparison_states import make_simple_states


ROOT = Path(__file__).resolve().parents[1]


class SyntheticProblem:
    def __init__(self):
        self.seen_dimensions = []

    def hitting_time(self, rho, epsilon):
        self.seen_dimensions.append(rho.shape)
        if rho.shape != (16, 16):
            raise AssertionError("n=4 comparison must use a 16-dimensional density matrix")
        return 2.0 + float(np.real(rho[0, 0]))


class FourQubitSimpleStateTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/test_v1.json").read_text())
        self.features = np.array([[.6, .2, 1.]])

    def test_simple_recipes_are_four_qubit_states_and_details_serialize(self):
        problem = SyntheticProblem()
        evaluator = SimpleNamespace(problems=[problem], epsilon=.01,
                                    evaluators=[SimpleNamespace(hitting_time=lambda rho: problem.hitting_time(rho, .01))])
        def verify(problem, rho, elapsed, epsilon, tolerance):
            self.assertEqual(rho.shape, (16, 16))
            self.assertGreater(elapsed, 0)
            return {"valid": True, "threshold_residual": 0., "direct_spectral_norm": 0.}
        with patch.object(benchmark, "make_simple_states", wraps=make_simple_states) as states:
            with patch.object(benchmark, "verify_state", side_effect=verify) as verifier:
                times, details, checks = benchmark.simple_evaluation(self.features, evaluator, self.config, verify=True)
        self.assertEqual(states.call_args.kwargs["n"], 4)
        self.assertEqual(set(times), set(self.config["simple_methods"]))
        self.assertEqual(problem.seen_dimensions, [(16, 16)] * 8)
        self.assertEqual(verifier.call_count, 8)
        self.assertTrue(all(check["valid"] for check in checks))
        for name in self.config["simple_pure_methods"]:
            self.assertEqual(np.asarray(details[0][name]["angles"]).shape, (4, 2))
        self.assertNotIn("rho", details[0]["zero"])
        json.dumps(details, allow_nan=False)

    def test_nonpositive_simple_hitting_time_is_rejected(self):
        evaluator = SimpleNamespace(evaluators=[SimpleNamespace(hitting_time=lambda rho: 0.)], epsilon=.01)
        with self.assertRaisesRegex(ArithmeticError, "positive finite"):
            benchmark.simple_evaluation(self.features, evaluator, self.config)


class SharedReferenceProvenanceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        (self.folder / "records").mkdir()
        self.record = {"id": "synthetic_0", "split": "test",
                       "parameters": {"hx_over_J": .6, "hz_over_J": .2, "beta_J": 1.},
                       "shared_angle_reference": {"theta": .43, "t_epsilon": 11.25}}
        self.path = self.folder / "records/synthetic_0.json"
        self.arrays = {"id": np.array(["synthetic_0"]), "features": np.array([[.6, .2, 1.]]),
                       "shared_time": np.array([11.25])}

    def test_shared_angle_is_duplicated_in_edge_bulk_order(self):
        self.path.write_text(json.dumps(self.record))
        result = benchmark.load_shared_angles(self.folder, "test", self.arrays)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_array_equal(result, [[.43, .43]])

    def test_shared_reference_requires_matching_split_features_id_time_and_finite_angle(self):
        variants = []
        for key, value in [("id", "different_id"), ("split", "train")]:
            record = copy.deepcopy(self.record)
            record[key] = value
            variants.append(record)
        for key, value in [("theta", float("nan")), ("t_epsilon", 11.26)]:
            record = copy.deepcopy(self.record)
            record["shared_angle_reference"][key] = value
            variants.append(record)
        record = copy.deepcopy(self.record)
        record["parameters"]["hx_over_J"] = .61
        variants.append(record)
        for index, record in enumerate(variants):
            with self.subTest(index=index):
                self.path.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "Shared reference does not match"):
                    benchmark.load_shared_angles(self.folder, "test", self.arrays)


class SyntheticFrozenTestTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.dataset = self.root / "data/synthetic"
        self.training = self.root / "runs/synthetic_training"
        self.output = self.root / "runs/synthetic_final"
        self.dataset.mkdir(parents=True)
        self.training.mkdir(parents=True)
        (self.training / "best.pt").write_bytes(b"synthetic checkpoint; loader mocked")
        settings = json.loads((ROOT / "configs/edge_bulk_n4_v2.json").read_text())
        manifest = {"config_sha256": "a" * 64, "source_fingerprints": {}, "config": settings}
        (self.dataset / "manifest.json").write_text(json.dumps(manifest))
        (self.training / "manifest.json").write_text(json.dumps({
            "artifacts_sha256": {"best.pt": self.sha(self.training / "best.pt")},
            "provenance": {"source_fingerprints": {}},
            "selected_seed": 11, "selected_epoch": 1850,
        }))
        self.config = json.loads((ROOT / "configs/edge_bulk_test_v1.json").read_text())
        self.config.update(experiment="edge_bulk_synthetic_final", dataset="data/synthetic",
                           checkpoint="runs/synthetic_training/best.pt", output_directory="runs/synthetic_final",
                           expected_dataset_config_sha256="a" * 64,
                           expected_checkpoint_sha256=self.sha(self.training / "best.pt"),
                           expected_training_manifest_sha256=self.sha(self.training / "manifest.json"),
                           expected_dataset_manifest_sha256=self.sha(self.dataset / "manifest.json"))
        self.config["interpolation"]["kernels"] = ["thin_plate_spline", "cubic"]
        self.config["interpolation"]["smoothing"] = [0, 1e-4]
        self.config["bootstrap"]["resamples"] = 20
        self.config["timing"].update(warmup_calls=1, single_repeats=1, batch_repeats=1)
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config))
        self.arrays = {split: self.make_arrays(split, x) for split, x in
                       [("train", .3), ("validation", .5), ("test", .8)]}
        self.loads, self.fit_calls, self.shared_calls = [], [], []
        self.addCleanup(patch.stopall)
        patch.object(benchmark, "ROOT", self.root).start()
        patch.object(benchmark, "sha", side_effect=self.sha).start()
        patch.object(benchmark, "audit_refined_dataset", return_value={"passed": True}).start()
        patch.object(benchmark, "load_split", side_effect=self.load_split).start()
        patch.object(benchmark, "load_shared_angles", side_effect=self.shared_angles).start()
        patch.object(benchmark, "load_model", return_value=(object(), {"seed": 11, "epoch": 1850})).start()
        patch.object(benchmark, "predict_angles", side_effect=lambda model, x: np.tile([.12, .22], (len(x), 1))).start()
        patch.object(benchmark, "CachedEdgeBulkEvaluator", side_effect=self.make_evaluator).start()
        patch.object(benchmark, "TwoAngleInterpolator", side_effect=self.make_interpolator).start()
        patch.object(benchmark, "simple_evaluation", side_effect=self.simple_evaluation).start()
        patch.object(benchmark, "timing", return_value={"synthetic_timing": True}).start()

    @staticmethod
    def sha(path):
        path = Path(path)
        # Synthetic source files are represented by stable identifiers. All
        # actual temporary artifacts/checkpoints are hashed from their bytes.
        payload = path.read_bytes() if path.is_file() else str(path).encode()
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def make_arrays(split, hx):
        n = 8
        features = np.column_stack([np.repeat([hx, hx + .01], 4),
                                    np.full(n, .2), np.tile([.75, 1., 1.25, 1.5], 2)])
        return {"id": np.array([f"{split}_{i}" for i in range(n)]),
                "group_id": np.repeat([f"{split}_g0", f"{split}_g1"], 4),
                "features": features, "theta": np.zeros((n, 2)),
                "teacher_time": np.full(n, 10.), "shared_time": np.full(n, 10.2)}

    def assert_frozen(self):
        path = self.output / "selection.json"
        self.assertTrue(path.is_file(), "test features must not load before saved selection")
        selection = json.loads(path.read_text())
        self.assertEqual(selection["status"], "frozen_before_test_prediction")
        manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(manifest["selection_sha256"], self.sha(path))
        self.assertEqual(selection["fit_ids"], self.arrays["train"]["id"].tolist())
        self.assertEqual(selection["selection_ids"], self.arrays["validation"]["id"].tolist())
        return selection, manifest

    def load_split(self, directory, split):
        self.assertEqual(Path(directory), self.dataset)
        if split == "test":
            _, manifest = self.assert_frozen()
            self.assertEqual(manifest["status"], "comparisons_frozen")
            self.assertFalse(manifest["test_evaluated"])
        self.loads.append(split)
        return {k: v.copy() for k, v in self.arrays[split].items()}

    def shared_angles(self, directory, split, arrays):
        self.shared_calls.append(split)
        if split == "test":
            self.assert_frozen()
        np.testing.assert_array_equal(arrays["id"], self.arrays[split]["id"])
        return np.full((len(arrays["id"]), 2), .2)

    def make_evaluator(self, features, teacher_time, physics):
        self.assertEqual(physics["training_n"], 4)
        self.assertFalse(np.array_equal(features, self.arrays["train"]["features"]))
        parent = self
        class Evaluator:
            epsilon = .01
            def evaluate(self, angles):
                angles = np.asarray(angles)
                parent.assertEqual(angles.shape, (len(features), 2))
                times = 10. + np.abs(angles[:, 0])
                ratio = times / teacher_time
                return {"times": times.tolist(), "ratios": ratio.tolist(),
                        "summary": {"mean_ratio": float(np.mean(ratio))}}
            def verify_predictions(self, angles, tolerance):
                return {"valid": True, "rows": [{"index": i, "valid": True,
                         "trace_distance_residual": 0., "direct_spectral_norm": 0.}
                         for i in range(len(angles))]}
        return Evaluator()

    def make_interpolator(self, features, theta, bounds, *, method, kernel=None, smoothing=None, **kwargs):
        np.testing.assert_array_equal(features, self.arrays["train"]["features"])
        np.testing.assert_array_equal(theta, self.arrays["train"]["theta"])
        self.fit_calls.append((method, kernel, smoothing))
        value = {"linear": .3, "nearest": .4}.get(method, .1 if kernel == "cubic" else .2)
        if smoothing:
            value += .01
        return SimpleNamespace(fallback_count=0, component_fallback_counts=[0, 0],
                               predict=lambda x: np.tile([value, value + .05], (len(x), 1)))

    def simple_evaluation(self, features, evaluator, config, verify=False):
        is_test = np.array_equal(features, self.arrays["test"]["features"])
        values = {"zero": 20., "plus": 18., "one": 22., "field_aligned": 15.,
                  "maximally_mixed": 12., "onsite_thermal": 13.,
                  "balanced_zeros_ones": 14., "interacting_meanfield": 16.}
        if is_test:
            self.assert_frozen()
            values = {name: 11. if name == "zero" else 20. for name in values}
        times = {name: np.full(len(features), value) for name, value in values.items()}
        checks = ([{"index": i, "method": name, "valid": True,
                    "threshold_residual": 0., "direct_spectral_norm": 0.}
                   for i in range(len(features)) for name in values] if verify else [])
        return times, [{} for _ in features], checks

    def test_choices_and_hash_are_frozen_before_first_test_load(self):
        result = benchmark.run(self.config_path)
        self.assertEqual(self.loads, ["train", "validation", "test"])
        self.assertEqual(len(self.fit_calls), 6)
        selection, manifest = self.assert_frozen()
        self.assertEqual(selection["selected_rbf"]["kernel"], "cubic")
        self.assertEqual(selection["selected_rbf"]["smoothing"], 0)
        # The synthetic test ranking deliberately reverses the validation
        # ranking; deployable comparator selection must remain unchanged.
        self.assertEqual(selection["selected_simple_any"], "maximally_mixed")
        self.assertEqual(selection["selected_simple_pure"], "field_aligned")
        self.assertEqual(selection["selected_simple_shared"], "field_aligned")
        self.assertEqual(manifest["status"], "completed_frozen_test")
        self.assertTrue(manifest["test_evaluated"])
        self.assertTrue(result["physical_checks"]["all_passed"])
        self.assertEqual(result["physical_checks"]["count"], 8 * 14)

    def test_two_angle_csv_and_shared_teacher_reference_are_unambiguous(self):
        benchmark.run(self.config_path)
        with np.load(self.output / "predictions.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        methods = ["teacher", "shared_teacher", "nn", "rbf", "linear", "nearest"]
        for method in methods:
            self.assertEqual(arrays["theta_" + method].shape, (8, 2))
        np.testing.assert_array_equal(arrays["theta_shared_teacher"], np.full((8, 2), .2))
        np.testing.assert_array_equal(arrays["time_shared_teacher"], self.arrays["test"]["shared_time"])
        with (self.output / "predictions.csv").open(newline="") as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames
            rows = list(reader)
        self.assertEqual(len(rows), 8)
        for method in methods:
            self.assertIn("theta_edge_" + method, names)
            self.assertIn("theta_bulk_" + method, names)
            self.assertNotIn("theta_" + method, names)
            for i, row in enumerate(rows):
                self.assertEqual(float(row["theta_edge_" + method]), arrays["theta_" + method][i, 0])
                self.assertEqual(float(row["theta_bulk_" + method]), arrays["theta_" + method][i, 1])
        self.assertIn("test", self.shared_calls)

    def test_shared_teacher_stored_time_must_reproduce(self):
        self.arrays["test"]["shared_time"][:] = 11.0
        with self.assertRaisesRegex(ArithmeticError, "teacher times do not reproduce"):
            benchmark.run(self.config_path)
        self.assertEqual(json.loads((self.output / "manifest.json").read_text())["status"], "failed")

    def test_changed_checkpoint_rejected_before_test_features(self):
        (self.training / "best.pt").write_bytes(b"changed after declaration")
        with self.assertRaisesRegex(ValueError, "checkpoint has changed"):
            benchmark.run(self.config_path)
        self.assertNotIn("test", self.loads)


if __name__ == "__main__":
    unittest.main()
