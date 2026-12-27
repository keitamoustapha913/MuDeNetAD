import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_crowd import Crowd, envelope
from normal_parts.site_crowd_results import apply


class TestCrowd(unittest.TestCase):
    def setUp(self):
        self.part = np.zeros((80, 80), bool)
        self.part[10:70, 10:70] = True
        self.pts = np.array([[20, 30, 4], [50, 36, 3], [64, 48, 1]], float)
        self.model = Crowd(None, self.part, 10, 0, np.zeros((4, 30)), np.ones(30), 1.5)

    def test_extra_center_must_be_inside(self):
        p = self.pts.copy()
        p[-1, 0] = 2
        self.assertFalse(self.model.options(None, p))
        p = self.pts.copy()
        p[-1, 2] = 0
        self.assertFalse(self.model.options(None, p))

    def test_reject_foreign_component_even_when_not_last(self):
        z = np.zeros((3, 30))
        with patch("normal_parts.site_crowd.interiorvec", return_value=z):
            self.assertIn("verified", self.model.options(None, self.pts))
            z[1] = 1
            self.assertEqual(set(self.model.options(None, self.pts)), {"count"})

    def test_region_expands_for_protruding_component(self):
        m = envelope(self.part, self.pts, 10)
        self.assertTrue(m[48, 73])
        self.assertTrue(m[self.part].all())
        self.assertFalse(self.part[48, 73])

    def test_preserve_absent_or_broad_predictions(self):
        for m in (self.part, self.part & False):
            self.assertIs(self.model.refine(None, m), m)

    def test_replay_preserves_broad_masks(self):
        rows = {"a": [10, 2, 4], "b": [10, 1, 100]}
        counts = {key: [10, 7, 9] for key in rows}
        rec = [60, {"count": counts, "verified": counts}]
        self.assertEqual(apply(rows, rec), {"a": [10, 7, 9], "b": [10, 1, 100]})
        with self.assertRaises(ValueError):
            apply(rows, [60, {"count": {}, "verified": counts}])
