import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from curved_pool import SurfacePool, pooled
from curved_pool_audit import proposals


class PoolTests(unittest.TestCase):
    def test_pool_before_calibration_can_find_subthreshold_response(self):
        image = np.zeros((80, 80, 3), np.uint8)
        m = np.zeros((48, 48), "f")
        m[18:25, 18:25] = 0.7
        model = SurfacePool.__new__(SurfacePool)
        model.nets = []
        model.support = SimpleNamespace(scale=24)
        model.limits = np.array([0.8, 0.8, 0.8, 0.6])
        with (
            patch("curved_pool.crops", return_value=[((40, 40), None)]),
            patch("curved_pool.responses", return_value=[pooled([m] * 3)]),
        ):
            masks, ratios = model.options(image)
        self.assertTrue(masks[3].any())
        self.assertFalse(masks[4].any())
        self.assertGreater(ratios[3], 1)
        self.assertFalse(any(mask.any() for mask in masks[:3]))

    def test_no_surface_stays_empty_and_prior_is_preserved(self):
        model = SurfacePool.__new__(SurfacePool)
        model.support = None
        mask = np.zeros((8, 8), bool)
        self.assertFalse(model.predict(np.zeros((8, 8, 3)), mask).any())
        existing = ~mask
        self.assertIs(model.predict(None, existing), existing)
        with self.assertRaises(ValueError):
            SurfacePool([], [], [1, 1, 1])

    def test_audit_rejects_missing_alarm_and_impossible_vote(self):
        prior = {"x": [5, 0, 0], "good": [0, 0, 0]}
        data = [
            [1] * 4,
            [0.8] * 4,
            {"x": [[0.4, 0.4, 0.4, 1.1], [[5, 0, 0]] * 3 + [[5, 2, 2], [5, 0, 0]]]},
        ]
        row = ["p", [1, 2, 3], 2, data]
        self.assertEqual(proposals(row, set(prior), prior, 3), {"x": [5, 2, 2]})
        data[1][0] = 1.2
        with self.assertRaises(ValueError):
            proposals(row, set(prior), prior, 3)
        data[1][0] = 0.8
        data[2]["x"][1][4] = [5, 1, 1]
        with self.assertRaises(ValueError):
            proposals(row, set(prior), prior, 3)
