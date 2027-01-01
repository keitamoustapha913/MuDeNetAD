import unittest
from unittest.mock import patch

import numpy as np

from context_extent import Extent, ExtentReview
from context_truncation import Direction, tile


def part(y):
    return (0, 40, 10, np.array([60.0, y]), np.array([1.0, 0.0]), [])


class TruncationTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((90, 120, 3), np.uint8)
        rule = Extent(1, np.array([60, 60]), 5, 55, 9)
        self.model = Direction(ExtentReview(None, rule), [lambda x: x.mean((1, 2, 3))])

    def test_sign_removes_corresponding_end(self):
        self.im[:, :60] = 255
        a, b = (tile(self.im, part(20), 10, f) for f in (0.4, -0.4))
        self.assertGreater(a.mean(), 0)
        self.assertLess(b.mean(), 0)
        self.assertEqual(a.shape, (24, 32))

    @patch("context_truncation.ranked")
    def test_independent_ends(self, ranked):
        self.im[:40] = 255
        ranked.return_value = None, [(3, part(20)), (2, part(60))]
        votes, masks = self.model.propose(self.im)
        np.testing.assert_array_equal(votes, [[1, -1]])
        self.assertTrue(masks[-1][20, 90] and masks[-1][60, 30])
        self.assertFalse(masks[-1][20, 30] or masks[-1][60, 90])

    @patch("context_truncation.ranked")
    def test_abstain(self, ranked):
        ranked.return_value = None, [(2, part(20)), (1, part(60))]
        prior = np.zeros(self.im.shape[:2], bool)
        self.assertIs(self.model.refine(self.im, prior), prior)
        prior[0, 0] = True
        self.assertIs(self.model.refine(self.im, prior), prior)
        ranked.assert_called_once()

    @patch("context_truncation.ranked")
    def test_conflict_keeps_intact_match(self, ranked):
        self.model.review.rule = Extent(1, np.array([40, 60]), 5, 38, 9)
        self.model.offsets = np.array([[1.0, -1.0]])
        self.im[:40] = 255
        ranked.return_value = None, [(3, part(20)), (2, part(60))]
        _, masks = self.model.propose(self.im)
        self.assertTrue(masks[-2][20, 90])
        self.assertFalse(masks[-1][20, 90])
        self.assertTrue(masks[-1][60, 30])
