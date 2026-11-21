"""Negative audit checks: exact numerical policy and fail-closed replay."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from warmstart.mixed_nn import audit_results as audit
from tests.test_mixed_nn_model_objective import fixtures

ROOT = Path(__file__).resolve().parents[1]


class MixedAuditTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/"configs/mixed_nn_v1.json").read_text())

    def test_retry_tolerances_are_exact_even_below_generic_numeric_atol(self):
        declared = self.config["ode_retry_tolerances"]
        attempts = [{"rtol": pair[0], "atol": pair[1]} for pair in declared]
        audit.verify_retry_tolerances(attempts, declared)
        changed = copy.deepcopy(attempts)
        changed[1]["atol"] *= 10
        self.assertLess(abs(changed[1]["atol"]-attempts[1]["atol"]), 1e-12)
        with self.assertRaises(AssertionError): audit.verify_retry_tolerances(changed, declared)
        with self.assertRaises(AssertionError): audit.verify_retry_tolerances(attempts+[attempts[-1]], declared)

    def test_physical_report_rejects_missing_cases_wrong_methods_and_failed_checks(self):
        ids, methods, inputs = ["first", "second"], ["nn", "patch_teacher", "field_aligned"], {"hash": "fixed"}
        times = np.asarray([[2., 3., 4.], [5., 6., 7.]])
        rows = []
        for i, identifier in enumerate(ids):
            states = [{"method": method, "hitting_time": times[i, j],
                       "endpoint_feature_max_abs_error": 1e-12, "threshold_residual": 1e-12,
                       "maximum_hermiticity_error": 1e-14, "maximum_trace_error": 1e-14,
                       "minimum_density_eigenvalue": 1e-6, "nearby_before_time": times[i, j]-.001,
                       "nearby_after_time": times[i, j]+.001, "nearby_before_distance": .01001,
                       "nearby_after_distance": .00999} for j, method in enumerate(methods)]
            rows.append({"id": identifier, "target_max_abs_error": 1e-15, "stationary_residual": 1e-15, "states": states})
        report = {"status": "pending_validation", "inputs": inputs, "selected_ids": ids, "methods": methods,
                  "states_replayed": 6, "controls_changed": False, "used_for_model_selection": False,
                  "selection_rule": self.config["evaluation"]["physical_audit"], "replays": rows}
        audit.validate_physical_report(report, inputs, ids, times, methods, self.config)
        mutations = [lambda r: r["replays"].pop(),
                     lambda r: r["replays"][0]["states"].pop(),
                     lambda r: r["replays"][0]["states"][0].update(method="field_aligned"),
                     lambda r: r["replays"][0]["states"][0].update(nearby_before_distance=.009),
                     lambda r: r["replays"][0]["states"][0].update(threshold_residual=2e-7),
                     lambda r: r["replays"][0]["states"][0].update(maximum_trace_error=float("nan")),
                     lambda r: r.update(used_for_model_selection=True)]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                bad = copy.deepcopy(report); mutation(bad)
                with self.assertRaises(AssertionError): audit.validate_physical_report(bad, inputs, ids, times, methods, self.config)

    def test_independent_cached_contraction_replays_features_and_rejects_corruption(self):
        cases, references, *_ = fixtures()
        theta = np.random.default_rng(68).normal(size=(9, 6))
        case = cases["0"]
        expected = np.asarray([references[0].features(angles) for angles in theta])
        store = SimpleNamespace(get_case=lambda key: case, close=lambda: None, diagnostics=lambda: {"synthetic": True})
        with TemporaryDirectory() as temporary, patch.object(audit, "CaseStore", return_value=store):
            result = Path(temporary); (result/"records").mkdir()
            path = result/"records/0.npz"
            np.savez(path, theta=theta, patch_features=expected, patch_target=case["target"])
            report = audit.verify_cached_features(Path("unused"), [{"id": "0"}], result, self.config)
            self.assertEqual(report["states_replayed"], 9)
            self.assertLess(report["maximum_feature_error"], 2e-12)
            damaged = expected.copy(); damaged[2, 1] += 1e-5
            np.savez(path, theta=theta, patch_features=damaged, patch_target=case["target"])
            with self.assertRaises(AssertionError): audit.verify_cached_features(Path("unused"), [{"id": "0"}], result, self.config)


if __name__ == "__main__": unittest.main()
