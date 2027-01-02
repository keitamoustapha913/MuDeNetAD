import unittest

import cv2 as cv
import numpy as np

from normal_parts.shared_dense_arc_vote import candidates, longest, review


class ArcVoteTest(unittest.TestCase):
    def test_partial_band(self):
        im = np.zeros((110, 110, 3), "B")
        cv.ellipse(im, (57, 49), (19, 19), 0, 65, 295, (230, 230, 230), 7)
        points, scores = candidates(im, (15, 23), 1)
        self.assertGreater(scores[0], 0)
        np.testing.assert_allclose(points[0], [57, 49], atol=2)

    def test_no_edges(self):
        points, scores = candidates(np.zeros((80, 80, 3), "B"), (15, 23), 4)
        self.assertEqual(points.shape, (0, 2))
        self.assertEqual(len(scores), 0)

    def test_wrap(self):
        self.assertEqual(longest(np.array([True, False, True, True])), 3)
        self.assertEqual(longest(np.ones(6, bool)), 6)
        self.assertEqual(longest(np.zeros(6, bool)), 0)

    def test_preserve_unrelated_or_uncertain(self):
        old = np.zeros((100, 100), bool)
        old[:40, :40] = True
        gap = np.arange(128) < 40
        self.assertIs(review(old, (75, 75), gap, (15, 23), 55, 26), old)
        self.assertIs(review(old, (20, 20), gap, (15, 23), 55, 40), old)
        self.assertIs(review(old, (20, 20), ~gap, (15, 23), 55, 26), old)
        old[:50, :50] = True
        arc = review(old, (25, 25), gap, (15, 23), 55, 26)
        self.assertTrue(arc.any())
        self.assertFalse(arc[25, 25])
        self.assertLess(arc.sum(), old.sum())
