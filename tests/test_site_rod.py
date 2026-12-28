import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.site_rod import Rod, candidates, views


class TestRod(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((80, 140, 3), "B")
        self.im[:, 30:50] = 200
        mask = np.zeros(self.im.shape[:2], "B")
        for x in (20, 120):
            cv.circle(mask, (x, 40), 10, 1, -1)
        self.mask = mask > 0
        self.model = Rod(None, 10, 12, 2.0)

    def test_inward_and_reversible(self):
        _, ends = candidates(self.mask, 10)
        pair = views(self.im, ends, [10, 10], 10)
        np.testing.assert_array_equal(pair[0, :, :20], 200)
        np.testing.assert_array_equal(pair[1], 0)
        np.testing.assert_array_equal(
            pair[::-1], views(self.im, ends[::-1], [10, 10], 10)
        )

    def test_preserve_other_warnings(self):
        self.mask[40, 25] = False
        self.assertIsNone(candidates(self.mask, 10))
        for result in self.model.options(self.im, self.mask):
            self.assertIs(result, self.mask)
        self.assertIsNone(candidates(~self.mask, 10))
        self.assertIsNone(candidates(np.zeros_like(self.mask), 10))

    def test_margin_inclusive_fallback(self):
        with patch("normal_parts.site_rod.scores", return_value=np.array([[3.0, 5.0]])):
            forced, safe = self.model.options(self.im, self.mask)
        self.assertTrue(forced[40, 120])
        self.assertFalse(forced[40, 20])
        self.assertIs(safe, self.mask)

    def test_decisive_end(self):
        with patch("normal_parts.site_rod.scores", return_value=np.array([[6.0, 1.0]])):
            forced, safe = self.model.options(self.im, self.mask)
        self.assertTrue(safe[40, 20])
        self.assertFalse(safe[40, 120])
        np.testing.assert_array_equal(forced, safe)
        self.assertEqual(self.mask.sum(), 2 * safe.sum())

    def test_inactive(self):
        self.assertIsNone(Rod.learn(None, [self.im], [self.im], 42))
