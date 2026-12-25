import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.partial_context import PartialContext
from normal_parts.partial_context_results import verify
from normal_parts.role_exchange import RoleExchange, extent, rectangle


class TestRoleExchange(unittest.TestCase):
    def test_variant_envelope(self):
        patches = np.zeros((4, 40, 40), np.uint8)
        patches[2:] = 160
        patches[:, 8:32, 12:28] = 220
        lo, hi = extent(patches, np.array([0, 0, 1, 1]))
        np.testing.assert_array_equal(lo, [-8, -12])
        np.testing.assert_array_equal(hi, [8, 12])
        mask = np.zeros((40, 40), bool)
        rectangle(mask, lo, hi)
        self.assertEqual(mask.sum(), 8 * 12)
        self.assertIsNone(extent(np.full_like(patches, 200), np.array([0, 0, 1, 1])))

    def test_exchange_and_missing(self):
        centers = np.array([[20, 20], [20, 70]])
        field = SimpleNamespace(centers=centers, radius=10)
        frame = SimpleNamespace(estimate=lambda image: np.zeros(2))
        net = SimpleNamespace(classify=lambda values: np.array([1, 0]))
        half = np.array([[5, 5], [6, 2]])
        model = RoleExchange(
            frame, net, -np.ones((2, 2)), np.ones((2, 2)), -half, half, 0.0
        )
        image = np.zeros((100, 50, 3), np.uint8)
        row = np.array([[20, 70, 1], [20, 20, 1], [0, 0, -1]])
        masks = model.proposals(SimpleNamespace(field=field), image, row)
        self.assertIn("swap", masks)
        self.assertTrue(masks["swap"][20, 20])
        self.assertTrue(masks["swap"][70, 20])
        row[0, 2] = -1
        masks = model.proposals(SimpleNamespace(field=field), image, row)
        self.assertNotIn("swap", masks)
        self.assertFalse(masks["missing"][20, 20])
        self.assertTrue(masks["missing"][70, 20])

    def test_priority(self):
        model = PartialContext(None, 0, None, None, None)
        for key in ["registered", "band", "visible", "paired"]:
            with patch.object(model, "proposals", return_value={key: 1}):
                self.assertEqual(model.predict(None, None, 0), 1)
        with patch.object(model, "proposals", return_value={}):
            self.assertEqual(model.predict(None, None, 0), 0)

    def test_bottle_counts(self):
        root = Path(__file__).resolve().parents[1]
        records = json.loads(
            (root / "normal_parts_partial_context_results.json").read_text()
        )
        for run in verify(root, records).values():
            prior = run["band"]
            self.assertGreater(prior["mean"], run["visible"]["mean"])
            self.assertGreater(run["swap"]["dice"], prior["dice"])
            self.assertGreater(run["registered"]["dice"], 80)
            self.assertGreater(run["registered"]["mean"], 80)
            self.assertEqual(run["registered"]["overlap"], 142)
            self.assertEqual(run["registered"]["clean"], prior["clean"])
