import itertools
import unittest

import cv2 as cv
import numpy as np

from fine_support import coverage


class CandidateLimitTests(unittest.TestCase):
    def test_components_and_clipped_tiles(self):
        field = np.array([[1, -3, 1], [-1, -1, 1], [1, -3, -5]], "f")
        truth = np.zeros((8, 7), bool)
        truth[:3, :3] = True
        truth[6:, 0] = True
        for threshold in (0, -2, -4):
            actual, hits, area, num, best = coverage(field, truth, threshold)
            n, ids = cv.connectedComponents(np.uint8(field > threshold))
            ids = ids.repeat(3, 0).repeat(3, 1)[:8, :7]
            self.assertEqual(num, n - 1)
            self.assertEqual(actual, truth.sum())
            self.assertEqual(hits, (truth & (ids > 0)).sum())
            self.assertEqual(area, (ids > 0).sum())
            scores = []
            for flags in itertools.product([False, True], repeat=num):
                mask = np.array([False, *flags])[ids]
                scores.append(200 * (truth & mask).sum() / (actual + mask.sum()))
            self.assertAlmostEqual(best, max(scores))

    def test_no_candidates(self):
        self.assertEqual(
            coverage(np.zeros((1, 1)), np.ones((2, 2), bool), 0), [4, 0, 0, 0, 0.0]
        )
