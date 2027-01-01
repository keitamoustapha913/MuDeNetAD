import unittest

import numpy as np

from normal_parts.grid_path import scores
from normal_parts.shared_trace import TraceReview, choose, regress


class TestTrace(unittest.TestCase):
    def test_no_grid(self):
        class Prior:
            def predict(self, x):
                return x

        image = np.ones((4, 4), bool)
        self.assertIs(TraceReview(Prior(), None).predict(image), image)

    def test_fragment_guard(self):
        opts = {"clip": (200, 100), "end": (2, 50)}
        self.assertEqual(choose(200, opts), "clip")
        self.assertIsNone(choose(300, opts))
        self.assertEqual(choose(0, opts), "end")
        self.assertIsNone(choose(0, {"linear": (1, 10)}))

    def test_axis_controls(self):
        x = np.ones((4, 3))
        batch = (None, np.zeros((4, 12)), np.ones(4), x, np.zeros(4), np.zeros(4))
        self.assertIsNone(regress(batch, 7))
        weights = np.arange(6).reshape(3, 2)
        for a, b in zip(
            scores(batch, weights), scores(batch, lambda v: v @ weights), strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_conditional_direction(self):
        x = np.repeat([[-1.0], [1.0]], 32, axis=0)
        batch = (None, np.tile(x, (1, 12)), np.ones(64), x, None, None)
        predict = regress(batch, 42)
        np.testing.assert_allclose(predict(x)[:, 0], x[:, 0], atol=0.1)
