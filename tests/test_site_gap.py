import unittest

import numpy as np

from normal_parts.site_gap import continuity, missing
from normal_parts.site_gap_results import apply


class GapTest(unittest.TestCase):
    def test_interpolate_break(self):
        fg = np.zeros((40, 60), bool)
        fg[8:13, :20] = True
        fg[18:23, 40:] = True
        score, mask = missing(fg, (0, 0), (30, 30))
        self.assertAlmostEqual(score, 1 / 3)
        self.assertTrue(mask[15, 30])
        self.assertFalse(mask[:, :20].any())
        self.assertFalse(mask[:, 40:].any())
        self.assertFalse(mask[0].any())

    def test_empty_span(self):
        score, m = missing(np.zeros((40, 60), bool), (0, 10), (10, 15))
        self.assertEqual(score, 1.0)
        self.assertEqual(m[:, 0].sum(), 10)
        self.assertEqual(m[:, -1].sum(), 15)

    def test_intact(self):
        fg = np.zeros((40, 60), bool)
        fg[3:9] = True
        score, m = missing(fg, (0, 0), (20, 20))
        self.assertEqual(score, 0.0)
        self.assertFalse(m.any())

    def test_preserve_prior(self):
        old = {"a": {"x": [8, 4, 6], "y": [4, 0, 0]}}
        data = {"a": {"42": {"photos": {"x": [1, 1, 1], "y": [0.4, 3, 7]}}}}
        self.assertEqual(apply(old, data, "42")["a"], {"x": [8, 4, 6], "y": [4, 3, 7]})
        self.assertEqual(old["a"]["y"], [4, 0, 0])

    def test_disconnected_overlapping_ends(self):
        fg = np.zeros((40, 60), bool)
        fg[8:13, :35] = True
        fg[18:23, 25:] = True
        self.assertEqual(missing(fg, (0, 0), (30, 30))[0], 0)
        score, mask = continuity(fg, (0, 0), (30, 30))
        self.assertGreater(score, 0)
        self.assertTrue(mask[15, 30])
        self.assertFalse(mask[:, 0].any())

    def test_tolerate_edge_uncertainty(self):
        fg = np.zeros((40, 60), bool)
        fg[8:13, 4:] = True
        self.assertEqual(continuity(fg, (0, 0), (30, 30))[0], 0)
        fg[8:13, :12] = False
        self.assertGreater(continuity(fg, (0, 0), (30, 30))[0], 0)
