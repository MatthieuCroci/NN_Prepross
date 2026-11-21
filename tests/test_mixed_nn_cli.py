"""User-interface contracts and independently checked preparation energy."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from main import WarmStartPredictor, normalize_input
from warmstart.mixed_nn.model import MixedChainNN
from warmstart.physics import product_density, site_operator


ROOT = Path(__file__).resolve().parents[1]


class MixedInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.checkpoint = Path(self.temporary.name) / "fixture.pt"
        torch.manual_seed(418)
        model = MixedChainNN({"hx": [.2, 1.], "hz_sites": [.1, .3]})
        with torch.no_grad():
            model.head.weight.normal_(0., .03)
            model.head.bias.fill_(8.)  # Exercise canonical wrapping without changing the prepared state.
        torch.save({"schema_version": 1, "architecture": model.architecture,
                    "model_details": model.model_details, "input_bounds": model.input_bounds,
                    "training_sizes": [6, 8, 12, 16, 20], "model_state_dict": model.state_dict()}, self.checkpoint)

    def run_cli(self, *arguments):
        return subprocess.run([sys.executable, str(ROOT / "main.py"), "predict",
                               "--checkpoint", str(self.checkpoint), *arguments],
                              cwd=ROOT, capture_output=True, text=True, check=False)

    def test_public_preparation_energy_matches_explicit_hamiltonian(self):
        predictor = WarmStartPredictor(self.checkpoint)
        fields = [.12, .18, .24, .27, .20, .14]
        result = predictor.predict(hx=.6, hz_sites=fields)
        theta = np.asarray(result["angles_rad"])
        self.assertEqual(theta.shape, (6,))
        self.assertTrue(np.all(theta >= -np.pi) and np.all(theta < np.pi))
        state = product_density(np.column_stack((theta, np.zeros(6))))
        xs = [site_operator("x", i, 6) for i in range(6)]
        zs = [site_operator("z", i, 6) for i in range(6)]
        h = -sum(zs[i] @ zs[i + 1] for i in range(5)) - .6 * sum(xs) - sum(v * z for v, z in zip(fields, zs))
        self.assertAlmostEqual(result["initial_energy"], float(np.trace(h @ state).real), places=12)
        reflected = predictor.predict(hx=.6, hz_sites=fields[::-1])
        np.testing.assert_allclose(reflected["angles_rad"], theta[::-1], atol=2e-12, rtol=2e-12)
        self.assertEqual(result["input_scope"], "trained_size_and_parameter_box")

    def test_json_input_output_roundtrip_and_readable_table(self):
        destination = Path(self.temporary.name) / "prediction.json"
        run = self.run_cli("--input", "examples/mixed_nn_site_fields.json", "--json", "--output", str(destination))
        self.assertEqual(run.returncode, 0, run.stderr)
        printed = json.loads(run.stdout)
        self.assertEqual(printed, json.loads(destination.read_text()))
        self.assertEqual(printed["input"]["n"], 20)
        self.assertEqual(len(printed["angles_rad"]), 20)
        self.assertEqual(printed["model_parameters"], 74817)
        readable = self.run_cli("--n", "6", "--hx", ".6", "--hz", ".2")
        self.assertEqual(readable.returncode, 0, readable.stderr)
        self.assertIn("Ry angle (rad)", readable.stdout)
        self.assertIn("Initial product-state energy", readable.stdout)

    def test_invalid_physics_and_explicit_extrapolation_contract(self):
        for p in ({"n": 20, "hx": .6, "hz": .2, "beta": 1.},
                  {"n": 20, "hx": .6, "hz": .2, "J": .5},
                  {"n": 20, "hx": .6, "hz_sites": [.2] * 6},
                  {"n": 20, "hx": True, "hz": .2}):
            with self.assertRaises(ValueError):
                normalize_input(p)
        refused = self.run_cli("--n", "30", "--json")
        self.assertEqual(refused.returncode, 2)
        accepted = self.run_cli("--n", "30", "--allow-extrapolation", "--json")
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        result = json.loads(accepted.stdout)
        self.assertEqual(result["input_scope"], "extrapolation")
        self.assertEqual(len(result["angles_rad"]), 30)
        self.assertIn("Unvalidated extrapolation", accepted.stderr)
        ambiguous = self.run_cli("--input", "examples/mixed_nn_uniform.json", "--hx", ".4")
        self.assertEqual(ambiguous.returncode, 2)


if __name__ == "__main__":
    unittest.main()
