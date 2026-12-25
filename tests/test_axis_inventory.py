import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.axis_inventory import AxisInventory, decision, limits, patches, scores
from normal_parts.logical_scan_results import summarize


class InventoryTests(unittest.TestCase):
    def test_spare_can_replace_one_weak_proposal(self):
        held = np.array([[3, 2, -1], [-3, 1, 4], [4, 2, 0]])
        bounds = limits(held)
        self.assertEqual(bounds, (1, 0))
        for row in held:
            self.assertEqual(decision(row, bounds), 0)
        self.assertEqual(decision([2, -1, 3], bounds), 0)
        self.assertEqual(decision([2, -1, -2], bounds), -1)
        self.assertEqual(decision([2, 1, 3], bounds), 1)

    def test_average_over_rotations(self):
        im = np.random.default_rng(42).integers(0, 256, (50, 60, 3), dtype=np.uint8)
        row = np.array([[1, 2], [10, 30], [50, 32]])
        x = patches(im, row, 10)
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(576, 1))
        np.testing.assert_allclose(
            scores(net, x), scores(net, x.rot90(1, (-1, -2))), atol=1e-6
        )

    @patch("normal_parts.axis_inventory.masses")
    @patch("normal_parts.axis_inventory.scores")
    def test_intact_texture_vetoes_absence(self, verify, mass):
        image = np.zeros((30, 30, 3), np.uint8)
        row = np.array([[1, 2, 3], [10, 10, -1], [15, 16, -2]])
        verify.return_value = row[:, 2]
        model = AxisInventory(
            None,
            None,
            None,
            Mock(),
            None,
            Mock(radius=3),
            {"raw": (1, 0), "verified": (1, 0), "minimum": 10, "index": 0},
        )
        mass.return_value = np.array([[10]])
        self.assertEqual(set(model.masks(image, row)), {"unchecked"})
        mass.return_value = np.array([[9]])
        self.assertIn("verified", model.masks(image, row))

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]

        def load(name):
            return json.loads((root / f"normal_parts_{name}_results.json").read_text())

        compact, paired, results = map(
            load, ["set_balance", "axis_balance", "axis_inventory"]
        )
        for seed in ("42", "7"):
            record = results[seed]
            base = {
                k: [t, *m.get("restore", [0, 0])]
                for k, (t, m) in compact[seed]["images"].items()
            }
            prior = base | paired[seed]["changes"]["ranked"]
            self.assertEqual(summarize(prior), record["reports"]["paired"])
            for name, changes in record["changes"].items():
                for key, (t, h, p) in changes.items():
                    self.assertEqual(base[key], [t, 0, 0])
                    self.assertTrue(0 <= h <= min(t, p))
                self.assertEqual(summarize(prior | changes), record["reports"][name])
