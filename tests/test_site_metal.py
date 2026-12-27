import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_metal import refine, select
from normal_parts.site_metal_results import apply


class MetalTests(unittest.TestCase):
    def setUp(self):
        self.limits = (0.7, {str(i): 5 for i in range(4)})
        self.strong = {str(i): 6 for i in range(4)}

    def test_require_confirmation_for_shrinkage(self):
        normal = self.limits[1]
        self.assertEqual(select(0, 100, 0.9, normal, self.limits, 0), "profile")
        self.assertIsNone(select(300, 100, 0.9, normal, self.limits, 0))
        self.assertEqual(select(300, 100, 0.9, self.strong, self.limits, 0), "profile")

    def test_weak_growth_only_for_empty(self):
        weak = {**self.strong, "3": 5}
        self.assertIsNone(select(0, 0, 0.4, weak, self.limits, 100))
        self.assertEqual(select(0, 0, 0.9, weak, self.limits, 100), "weak")
        self.assertIsNone(select(30, 0, 0.9, weak, self.limits, 100))
        self.assertEqual(select(30, 0, 0.9, self.strong, self.limits, 100), "strong")

    @patch("normal_parts.site_metal.glare.measure", return_value={})
    @patch("normal_parts.site_metal.texture.agreement", return_value=0.9)
    @patch("normal_parts.site_metal.texture.candidates")
    def test_replay_matches_live_weak_mask(self, candidates, agree, measure):
        old = np.zeros((8, 8), bool)
        mask = ~old
        scores = {**self.strong, "3": 2}
        candidates.return_value = {k: (v, mask) for k, v in scores.items()}
        fit = (None, {"minimum": 5}, None, None, None, self.limits)
        self.assertIs(refine(None, fit, None, old), mask)
        rows = {"n": {"k": [80, 0, 0]}}
        a = {"n": {"images": {"k": [80, {}, {}]}}}
        opts = {k: [v, [12, 64], [20, 80], [30, 100]] for k, v in scores.items()}
        b = {"n": {"cal": [self.limits], "images": {"k": [80, 0.9, opts]}}}
        self.assertEqual(apply(rows, {"n"}, a, b)["n"]["k"], [80, 12, 64])
        self.assertEqual(rows["n"]["k"], [80, 0, 0])
        with self.assertRaises(ValueError):
            apply(rows, set(), a, b)
