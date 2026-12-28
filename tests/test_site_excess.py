import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_excess import Excess, candidate, region, sample
from normal_parts.site_excess_results import review


class ExcessTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((20, 30, 3), "B")
        self.im[3:7, 3:7, 2] = 255
        self.im[12:15, 19:22, 2] = 255
        self.mask = np.ones(self.im.shape[:2], bool)
        self.p = np.array([[5, 5, 3], [20, 13, -1]])

    def test_spare_is_not_a_reference(self):
        row = sample(self.im, self.p, self.mask, 100, 0)
        m = candidate(row, 4)
        self.assertEqual(m.sum(), 9)
        self.assertTrue(m[13, 20])
        self.assertIsNone(candidate(row, 30))

    def test_ambiguous_count_or_location(self):
        for scores in [[1, 1], [0, -1]]:
            self.p[:, 2] = scores
            self.assertIsNone(sample(self.im, self.p, self.mask, 100, 0))
        self.p[:, 2] = [3, -1]
        self.mask[5, 5] = False
        self.assertIsNone(sample(self.im, self.p, self.mask, 100, 0))

    def test_neighbor_excluded(self):
        a, b = np.zeros((2, 20, 30), bool)
        a[:, :10] = True
        b[:, 15:] = True
        m = region([a, b], 0, 12)
        self.assertTrue(m[:, 10].all())
        self.assertFalse(m[:, 12:].any())

    def test_live_and_archived_decisions(self):
        detector = SimpleNamespace(locate=lambda im: (self.p[:, :2], self.p[:, 2]))
        model = Excess(detector, self.mask, 100, 0, {"learned": 4}, {"learned": 8})
        for size, want in [(0, 9), (4, 9), (5, 5)]:
            old = np.zeros_like(self.mask)
            old.flat[:size] = True
            self.assertEqual(model.refine(self.im, old).sum(), want)
            self.assertEqual(
                review({"a": [10, 0, size]}, {"learned": {"a": [10, 9, 9]}}, "learned")[
                    "a"
                ][2],
                want,
            )
        model.maxima["learned"] = 9
        self.assertFalse(model.options(self.im))
