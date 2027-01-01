import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_unpaired import Extent, Inspector, Unpaired, unmatched


class UnpairedTest(unittest.TestCase):
    def setUp(self):
        self.pair = SimpleNamespace(
            tolerance=2, shortfall=lambda pts: 20 - np.linalg.norm(pts[1] - pts[0])
        )
        self.points = np.array([[0, 0], [20, 0], [5, 4]])

    def test_select_by_compatibility_independent_of_order(self):
        for i in range(3):
            np.testing.assert_array_equal(
                unmatched(self.pair, np.roll(self.points, i, axis=0)), [5, 4]
            )

    def test_ambiguous_and_incompatible(self):
        self.assertIsNone(unmatched(self.pair, self.points[:2]))
        self.assertIsNone(unmatched(self.pair, self.points * 4))
        self.assertIsNone(unmatched(self.pair, np.array([[0, 0], [20, 0], [40, 0]])))

    def test_asymmetric_margin_rotates_with_component(self):
        obj = Extent(
            None,
            np.array([20, 20]),
            np.array([[0, 1], [-1, 0]]),
            np.array([10, 8]),
            None,
            None,
        )
        y, x = np.where(obj.project(np.array([6, 4]), (60, 60)))
        self.assertEqual((x.min(), x.max(), y.min(), y.max()), (14, 26, 15, 31))

    def test_preserve_full_warning(self):
        self.pair.points = lambda image: self.points
        prior = np.ones((20, 30), bool)
        model = Unpaired(self.pair, None, np.ones(2))
        self.assertIs(model.options(None, prior)["complete"], prior)

    def test_ineligible(self):
        self.assertIsNone(Unpaired.learn(None, None, []))
        fallback = SimpleNamespace(predict=lambda image: image)
        self.assertIs(Inspector(fallback, None).predict(self.points), self.points)
