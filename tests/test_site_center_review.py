import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_center_review import CenterReview


class CenterTests(unittest.TestCase):
    def setUp(self):
        self.check = CenterReview(
            SimpleNamespace(radius=16), None, None, 1, 2, 9, 7, {3: 3, 5: 4}
        )
        self.points = np.array([[20, 20, 4], [60, 60, 3], [40, 40, 0]], float)
        self.blank = np.zeros((80, 80), bool)
        self.err = np.zeros((2, 32, 32), "f")
        self.ctx = self.err.copy()

    def inspect(self):
        return self.check.review(self.blank, self.points, self.err, self.ctx)

    def test_require_two_scales_at_weakest_center(self):
        self.ctx[1, 10:22, 10:22] = 3.5
        raw = self.inspect()
        self.assertTrue(raw[2].any())
        self.assertFalse(raw[-1].any())
        self.ctx[1, 10:22, 10:22] = 6
        self.assertTrue(self.inspect()[-1][60, 60])
        self.points[1, 2] = 1.5
        self.assertFalse(self.inspect()[-1].any())

    def test_reconstruction_and_floor(self):
        self.err[0, 10:22, 10:22] = 8
        maximum, robust, *_ = self.inspect()
        self.assertFalse(maximum.any())
        self.assertTrue(robust[20, 20])
        self.points[0, 2] = 0
        self.assertFalse(self.inspect()[-1].any())

    def test_prior_is_protected(self):
        self.blank[1, 1] = True
        self.assertTrue(
            all(m is self.blank for m in self.check.options(None, self.blank))
        )

    def test_missing_model(self):
        self.assertIsNone(CenterReview.learn(None, None, None, 7))
