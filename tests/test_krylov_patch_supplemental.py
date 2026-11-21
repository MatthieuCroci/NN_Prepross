"""Small-system and mocked freeze checks for the supplementary n8 protocol."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.linalg import expm

from warmstart.krylov_patch import backend, supplemental
from warmstart.patch_study.backend import build_problem as dense_problem
from warmstart.teacher import _Evaluator
from warmstart.physics import product_density
from tests.test_patch_backend import tensor_operator, default_specs

CONFIG = json.loads((Path(__file__).parents[1] / "configs/krylov_patch_n8_v1.json").read_text())


class SupplementalTests(unittest.TestCase):
    def test_pauli_moments_preserve_complex_y_signs(self):
        vector = np.array([1., 1j, .3 - .2j, -.7])
        vector /= np.linalg.norm(vector)
        rho = np.outer(vector, vector.conj())
        specs = default_specs(2)
        expected = [np.trace(tensor_operator(2, spec) @ rho).real for spec in specs]
        np.testing.assert_allclose(supplemental.physical_moments(rho, specs, 2), expected, atol=1e-13)

    def test_direct_trajectory_matches_dense_reference_before_and_after_endpoint(self):
        problem = backend.build_problem(.6, [.12, .27], .75)
        dense = dense_problem(.6, [.12, .27], .75)
        angles = np.array([.7, 1.2])
        rho = product_density(np.column_stack([angles, np.zeros(2)]))
        truth = _Evaluator(dense, .01, 1e-9, 1e-10).hitting_time(rho)
        specs = default_specs(2)
        for tau in (.01, 8.):
            config = copy.deepcopy(CONFIG)
            config["tau"] = tau
            result = supplemental.direct_trajectory(problem, angles, specs, config)
            self.assertAlmostEqual(result["hitting_time"], truth, places=6)
            self.assertTrue(result["all_checks_valid"])
            self.assertLess(result["crossing_residual"], 1e-7)
            energy = dense.energy_vectors.conj().T @ rho @ dense.energy_vectors
            evolved = (expm(tau * dense.liouvillian) @ energy.reshape(-1)).reshape(4, 4)
            laboratory = dense.energy_vectors @ evolved @ dense.energy_vectors.conj().T
            expected = [np.trace(tensor_operator(2, spec) @ laboratory).real for spec in specs]
            np.testing.assert_allclose(result["endpoint_moments"], expected, atol=1e-8, rtol=1e-8)
        config = copy.deepcopy(CONFIG)
        config["tau"], config["ode"]["maximum_time"] = .001, .002
        with self.assertRaises(ArithmeticError):
            supplemental.direct_trajectory(problem, angles, specs, config)

    def test_selected_unique_trajectories_are_frozen_before_any_truth(self):
        design = supplemental.make_design(CONFIG)
        self.assertEqual(design, supplemental.make_design(copy.deepcopy(CONFIG)))
        self.assertEqual(len(design), 2)
        item = design[0]
        theta = np.repeat(np.linspace(-1, 1, 128)[:, None], 8, axis=1)
        pool = {"theta": theta, "labels": np.asarray([str(i) for i in range(128)]), "metadata": {}}
        calls = []

        class Dynamics:
            def __init__(self, *args, buffer=None, problem_factory=None, **kwargs):
                self.offset = 0. if buffer is None else buffer / 10
                self.target = np.zeros(87)
                self.specs = tuple(default_specs(8))
                if problem_factory is not None:
                    problem_factory(0, 7)

            def expectations_batch(self, controls):
                return np.repeat((controls[:, 0] + self.offset)[:, None], 87, axis=1)

            def diagnostics(self):
                return {}

        class Thermal:
            def __init__(self, *args, buffer=None, **kwargs):
                self.target = np.full(87, buffer / 10)

            def diagnostics(self):
                return {}

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)

            def trajectory(problem, angles, specs, config):
                selection = json.loads((folder / (item["id"] + ".selection.json")).read_text())
                self.assertTrue(selection["frozen_before_any_direct_trajectory"])
                index = int(np.argmin(np.abs(theta[:, 0] - angles[0])))
                self.assertIn(index, selection["selected_indices"].values())
                self.assertNotIn(index, calls)
                calls.append(index)
                return {"hitting_time": 10. + angles[0], "all_checks_valid": True,
                        "endpoint_moments": np.full(87, angles[0])}

            with patch.object(supplemental, "make_candidates", return_value=pool), \
                    patch.object(supplemental, "DynamicsEvaluator", Dynamics), \
                    patch.object(supplemental, "thermal_targets", Thermal), \
                    patch.object(supplemental, "build_problem", return_value=SimpleNamespace()), \
                    patch.object(supplemental, "direct_trajectory", side_effect=trajectory), \
                    patch("builtins.print"):
                record = supplemental.evaluate_case(item, CONFIG, folder)
            selected = record["selection"]["selected_indices"]
            self.assertEqual(calls, sorted(set(selected.values())))
            self.assertLessEqual(len(calls), 8)
            self.assertFalse(record["best_pool_hitting_time_available"])
            self.assertEqual(record["selection_sha256"], supplemental.sha(folder / (item["id"] + ".selection.json")))
            with np.load(folder / (item["id"] + ".npz"), allow_pickle=False) as arrays:
                np.testing.assert_array_equal(arrays["true_candidate_indices"], calls)
                self.assertEqual(len(arrays["true_times_selected"]), len(calls))
                self.assertNotIn("true_times", arrays.files)
                for bd, bt in CONFIG["methods"]:
                    name = f"d{bd}_t{bt}"
                    expected = (theta[:, 0] + bd / 10 - bt / 10) ** 2
                    np.testing.assert_allclose(arrays[f"reward_{name}"], expected, atol=1e-13)
                    self.assertEqual(selected[name], int(np.argmin(arrays[f"reward_{name}"])))
                    self.assertTrue(record["methods"][name]["deployable"])
                for bd in CONFIG["exact_target_diagnostics"]:
                    name = f"d{bd}_full_thermal_oracle"
                    np.testing.assert_allclose(arrays[f"reward_{name}"], (theta[:, 0] + bd / 10) ** 2)
                    self.assertFalse(record["methods"][name]["deployable"])
                    self.assertEqual(selected[name], int(np.argmin(arrays[f"reward_{name}"])))


if __name__ == "__main__":
    unittest.main()
