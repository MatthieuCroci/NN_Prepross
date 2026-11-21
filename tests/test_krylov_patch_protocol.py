"""Synthetic checks of independent dynamics/thermal buffers and fixed choices."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from warmstart.krylov_patch import benchmark

CONFIG = json.loads((Path(__file__).parents[1] / "configs/krylov_patch_v1.json").read_text())


class KrylovPatchProtocolTests(unittest.TestCase):
    def test_design_and_methods_are_fixed_without_posthoc_selection(self):
        design = benchmark.make_design(CONFIG)
        self.assertEqual(design, benchmark.make_design(copy.deepcopy(CONFIG)))
        self.assertEqual(len(design), 27)
        self.assertEqual(len({row["id"] for row in design}), 27)
        for n in (4, 5, 6):
            rows = [row for row in design if row["n"] == n]
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(row["scope"] == "exact_audit" for row in rows))
        self.assertEqual([row["n"] for row in design if row["scope"] == "scaling_only"], [10, 20, 40])
        methods = benchmark.method_specifications(CONFIG)
        self.assertEqual([(m["dynamics_buffer"], m["thermal_buffer"]) for m in methods],
                         [(1, 1), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4)])
        methods[0]["thermal_buffer"] = 999
        self.assertEqual(CONFIG["methods"][0]["thermal_buffer"], 1)
        invalid = copy.deepcopy(CONFIG)
        invalid["methods"].append(dict(invalid["methods"][0]))
        with self.assertRaises(ValueError):
            benchmark.method_specifications(invalid)

    def test_deployable_scores_use_independent_thermal_buffers_before_truth(self):
        item = next(row for row in benchmark.make_design(CONFIG) if row["n"] == 4)
        thermal_calls, dynamic_calls = [], []
        theta = np.repeat(np.linspace(-1, 1, 128)[:, None], 4, axis=1)

        class Dense:
            def __init__(self, *args, buffer=None, problem_factory=None, **kwargs):
                self.buffer = buffer
                self.target = np.full(39, .1 if buffer is None else .1 * (buffer + 1))
                if problem_factory is not None:
                    problem_factory(0, 3)

            def expectations_batch(self, controls):
                return np.repeat((controls[:, 0] + (0 if self.buffer is None else self.buffer))[:, None], 39, axis=1)

            def diagnostics(self):
                return {}

        class Dynamics(Dense):
            def __init__(self, *args, buffer=None, **kwargs):
                dynamic_calls.append(buffer)
                super().__init__(*args, buffer=buffer, **kwargs)

        class Thermal:
            def __init__(self, *args, buffer=None, **kwargs):
                thermal_calls.append(buffer)
                self.target = np.full(39, .1 * (buffer + 1))

            def diagnostics(self):
                return {}

        case = self

        class Truth:
            def __init__(self, *args, **kwargs):
                case.assertEqual(dynamic_calls, [1, 2, 3])
                case.assertEqual(thermal_calls, [1, 2, 3, 4])
                self.state_evaluations = self.distance_evaluations = 0
                self.scaled_modes = np.ones((1, 1))

            def hitting_time(self, rho):
                self.state_evaluations += 1
                self.distance_evaluations += 1
                return 2. + float(rho[0, 0].real)

        pool = {"theta": theta, "labels": np.asarray([str(i) for i in range(128)]),
                "metadata": {}, "field_index": 3}
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(benchmark, "make_candidates", return_value=pool), \
                patch.object(benchmark, "PatchObservableEvaluator", Dense), \
                patch.object(benchmark, "DynamicsEvaluator", Dynamics), \
                patch.object(benchmark, "thermal_targets", Thermal), \
                patch.object(benchmark, "build_dense_problem", return_value=SimpleNamespace()), \
                patch.object(benchmark, "build_problem", return_value=SimpleNamespace()), \
                patch.object(benchmark, "TruthEvaluator", Truth):
            record = benchmark.evaluate_case(item, CONFIG, Path(temporary))
            with np.load(Path(temporary) / (item["id"] + ".npz"), allow_pickle=False) as arrays:
                for method in CONFIG["methods"]:
                    name, bd, bt = method["name"], method["dynamics_buffer"], method["thermal_buffer"]
                    features = np.repeat((theta[:, 0] + bd)[:, None], 39, axis=1)
                    target = np.full(39, .1 * (bt + 1))
                    expected = np.mean((features - target) ** 2, axis=1)
                    np.testing.assert_allclose(arrays[f"reward_{name}_deployable"], expected)
                    self.assertEqual(record["methods"][name]["variants"]["deployable"]["selected_index"], int(np.argmin(expected)))
                    np.testing.assert_allclose(arrays[f"reward_{name}_exact_target_diagnostic"],
                                               np.mean((features - .1) ** 2, axis=1))
                    np.testing.assert_allclose(arrays[f"reward_{name}_exact_features_diagnostic"],
                                               np.mean((arrays["exact_features"] - target) ** 2, axis=1))
            self.assertEqual(record["truth"]["state_evaluations"], 128)

    def test_scaling_path_has_no_full_dense_or_truth_oracle(self):
        item = next(row for row in benchmark.make_design(CONFIG) if row["n"] == 20)
        calls = []

        class Dynamics:
            def __init__(self, *args, buffer=None, **kwargs):
                calls.append(("dynamics", buffer))
                if "problem_factory" in kwargs:
                    raise AssertionError("Scaling must not retain an external spectrum cache")
                self.target = np.zeros(231)

            def expectations_batch(self, theta):
                return np.full((len(theta), 231), .25)

            def diagnostics(self):
                return {"max_patch_size": 6}

        class Thermal:
            def __init__(self, *args, buffer=None, **kwargs):
                calls.append(("thermal", buffer))
                self.target = np.full(231, .1)

            def diagnostics(self):
                return {"max_patch_size": 10}

        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(benchmark, "DynamicsEvaluator", Dynamics), \
                patch.object(benchmark, "thermal_targets", Thermal), \
                patch.object(benchmark, "PatchObservableEvaluator", side_effect=AssertionError("Full dense oracle used")), \
                patch.object(benchmark, "build_dense_problem", side_effect=AssertionError("Full dense builder used")), \
                patch.object(benchmark, "TruthEvaluator", side_effect=AssertionError("Full-chain timing oracle used")):
            record = benchmark.evaluate_case(item, CONFIG, Path(temporary))
            self.assertEqual(calls, [("dynamics", 2), ("thermal", 4)])
            self.assertFalse(record["exact_reference_available"])
            self.assertFalse(record["accuracy_claim"])
            self.assertFalse(record["global_optimum_certified"])
            with np.load(Path(temporary) / (item["id"] + ".npz"), allow_pickle=False) as arrays:
                self.assertNotIn("true_times", arrays.files)
                self.assertFalse(any(key.startswith("exact_") for key in arrays.files))
                np.testing.assert_allclose(arrays["reward_d2_t4_deployable"], .15 ** 2)

    def test_failed_backend_stops_before_truth_or_result_record(self):
        item = next(row for row in benchmark.make_design(CONFIG) if row["n"] == 20)
        with tempfile.TemporaryDirectory() as temporary, \
                patch.object(benchmark, "DynamicsEvaluator", side_effect=ArithmeticError("Krylov cap reached")), \
                patch.object(benchmark, "TruthEvaluator", side_effect=AssertionError("Truth should not be called")):
            with self.assertRaises(ArithmeticError):
                benchmark.evaluate_case(item, CONFIG, Path(temporary))
            self.assertFalse((Path(temporary) / (item["id"] + ".json")).exists())
            self.assertFalse((Path(temporary) / (item["id"] + ".npz")).exists())


if __name__ == "__main__":
    unittest.main()
