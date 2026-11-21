"""Periodic search and independently checked physical teacher targets."""

import json
from pathlib import Path
import unittest

import numpy as np

from warmstart.generate_data import make_design, validate_config
from warmstart.teacher import search_periodic, solve_instance, wrap_angle


CONFIG = json.loads((Path(__file__).parents[1]/"configs/pilot_v1.json").read_text())


class TeacherTests(unittest.TestCase):
    def test_periodic_boundary_and_separated_equal_minima(self):
        seam = search_periodic(lambda t: 1-np.cos(t-np.pi), 40, extra_angles=())
        self.assertLess(abs(wrap_angle(seam["theta_star"]-np.pi)), 1e-6)
        two = search_periodic(lambda t: 1-np.cos(2*t), 40, extra_angles=())
        angles = [x["theta"] for x in two["minima"] if x["value"] < 1e-10]
        self.assertTrue(any(abs(wrap_angle(t)) < 1e-5 for t in angles))
        self.assertTrue(any(abs(wrap_angle(t-np.pi)) < 1e-5 for t in angles))

    def test_actual_teacher_is_numerically_audited(self):
        r = solve_instance({"hx_over_J": .6, "hz_over_J": .2, "beta_J": 1.}, CONFIG)
        self.assertEqual(r["status"], "accepted", r.get("rejection_reasons"))
        self.assertTrue(r["quality"]["last_two_grids_agree"])
        v = r["independent_verification"]
        self.assertTrue(v["threshold_matches"] and v["nearby_threshold_bracket_matches"])
        self.assertTrue(v["evolution_and_state_checks_pass"])
        self.assertLessEqual(r["t_star"], r["baselines"]["field_aligned"]["t_epsilon"] + 1e-8)
        json.dumps(r, allow_nan=False)

    def test_invalid_sampler_cannot_silently_generate_labels(self):
        config = json.loads(json.dumps(CONFIG))
        config["physics"]["filter_fhat"] = "different_filter"
        with self.assertRaises(ValueError):
            validate_config(config)
        r = solve_instance({"hx_over_J": .6, "hz_over_J": .2, "beta_J": 1.}, config)
        self.assertEqual(r["status"], "rejected")
        self.assertIsNone(r["theta_star"])

    def test_design_has_no_hamiltonian_or_pilot_leakage(self):
        design = make_design(CONFIG, "dataset")
        pilot = make_design(CONFIG, "pilot")
        self.assertEqual(design, make_design(CONFIG, "dataset"))
        groups, fields = {}, {}
        for row in design:
            pair = tuple(row["parameters"][k] for k in ["hx_over_J", "hz_over_J"])
            self.assertEqual(fields.setdefault(pair, row["split"]), row["split"])
            groups.setdefault(row["group_id"], []).append(row)
        self.assertEqual(len(groups), 96)
        self.assertTrue(all(len(rows) == 4 for rows in groups.values()))
        self.assertEqual(len(design), 384)
        self.assertEqual(len(pilot), 16)
        pilot_fields = {tuple(r["parameters"][k] for k in ["hx_over_J", "hz_over_J"]) for r in pilot}
        self.assertFalse(set(fields) & pilot_fields)


if __name__ == "__main__":
    unittest.main()
