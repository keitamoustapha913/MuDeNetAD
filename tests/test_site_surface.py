import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_surface import inspect, reliable, select
from normal_parts.site_surface_results import apply


class SurfaceTests(unittest.TestCase):
    def test_reject_broad_validation_activation(self):
        self.assertFalse(reliable({"high": [6, 4, 2]}))
        self.assertTrue(reliable({"high": [6, 4, -1]}))

    def setUp(self):
        self.thin = {"chosen_3": 60, "chosen_7": 65, "fixed_7": 95}

    def test_require_complete_inventory_and_both_scales(self):
        self.assertIsNone(select(200, 100, False, {}, self.thin))
        self.assertIsNone(select(0, 100, True, {}, dict(self.thin, chosen_3=30)))
        self.assertEqual(select(0, 100, True, {}, self.thin), "fixed_7")

    def test_protect_local_warnings(self):
        self.assertIsNone(select(150, 100, True, {}, self.thin))
        self.assertEqual(select(151, 100, True, {}, {}), "clear")
        self.assertEqual(select(0, 100, False, {"prefer": 50}, {}), "prefer")

    @patch("normal_parts.site_surface.learn", return_value=None)
    def test_bypass(self, _):
        old = np.ones((5, 5), bool)
        self.assertIs(next(inspect([], [], [None], [old], 7)), old)

    @patch("normal_parts.site_surface.evidence", return_value={})
    @patch("normal_parts.site_surface.CalibratedInsert.learn")
    @patch("normal_parts.site_surface.fit_outline")
    @patch("normal_parts.site_surface.learn", return_value=(100,))
    def test_live_and_replay(self, fit, wide, narrow, evidence):
        wide.return_value.masks.return_value = {}
        narrow.return_value.limits = {"high": [2, 1, -1]}
        narrow.return_value.masks.return_value = {
            k: np.arange(200) < v for k, v in self.thin.items()
        }
        old = np.zeros(200, bool)
        mask = next(inspect([], [], [None], [old], 42))

        def report(opts):
            return {"42": {"limits": {"high": [2, 1, -1]}, "images": {"k": [20, opts]}}}

        data = (
            {"n": [100, {"k": {}}]},
            report({}),
            report({k: [10, v] for k, v in self.thin.items()}),
        )
        row = apply({"n": {"k": [20, 0, 0]}}, data, "42")["n"]["k"]
        self.assertEqual(row, [20, 10, int(mask.sum())])
        self.assertEqual(mask.sum(), 95)
