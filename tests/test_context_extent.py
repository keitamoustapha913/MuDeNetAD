import unittest

import numpy as np

from context_extent import Extent, ExtentReview


class TestExtent(unittest.TestCase):
    def setUp(self):
        self.normal = [[3, 60, 12], [2, 40, 10]]
        self.rule = Extent.calibrate(1, [[60, 10], [40, 10]], [self.normal])

    def test_confidence(self):
        self.assertIsNone(self.rule.route([[2, 30, 12]]))
        self.assertIsNone(self.rule.route([[2, 30, 12], [1, 40, 10]]))
        self.assertIsNone(Extent.calibrate(3, [[60, 10], [40, 10]], [self.normal]))

    def test_no_extension_for_complete_pair(self):
        self.assertIsNone(self.rule.route(self.normal[::-1]))
        self.assertIsNone(self.rule.route([[3, 55, 10], [2, 40, 10]]))

    def test_short_pair(self):
        self.assertEqual(self.rule.route([[2, 40, 12], [3, 40, 12]]), "matched_forward")

    def test_thin_remnant(self):
        pair = [[3, 50, 7], [2, 40, 12]]
        for order in (pair, pair[::-1]):
            self.assertEqual(self.rule.route(order), "matched_reverse")

    def test_unseen_size(self):
        self.assertEqual(self.rule.route([[3, 30, 7], [2, 60, 12]]), "matched_forward")

    def test_preserves_prior(self):
        prior = np.eye(4, dtype=bool)
        self.assertIs(ExtentReview(None, self.rule).refine(None, prior), prior)
