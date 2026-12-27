import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.learned_spread import SpreadInspector, collapsed, spread
from normal_parts.learned_spread_results import apply


class TestSpread(unittest.TestCase):
    def test_translation_and_contraction(self):
        im = np.zeros((96, 96, 3), np.uint8)
        im[20:50, 10:80] = 255

        def net(x):
            return x[:, :, :1] * 10

        a = spread(net, im)
        np.testing.assert_allclose(a, spread(net, np.roll(im, 5, axis=1)), rtol=1e-5)
        im[:, 40:] = 0
        self.assertLess(spread(net, im)[0], a[0])
        self.assertEqual(spread(net, im * 0), [0, 0, 0])

    def test_scope(self):
        self.assertTrue(collapsed([0.5, 1, 1]))
        self.assertTrue(collapsed([1, 1, 0]))
        self.assertFalse(collapsed([1, 0.5, 0.5]))
        self.assertTrue(collapsed([1, 0.5, 0.5], "extent"))
        inspector = SpreadInspector.__new__(SpreadInspector)
        inspector.prior, inspector.model = Mock(), Mock()
        im = np.zeros((10, 20, 3))
        inspector.model.ratios.return_value = [1, 1, 1]
        self.assertIs(inspector.predict(im), inspector.prior.predict.return_value)
        inspector.model.ratios.return_value = [0.5, 1, 1]
        self.assertEqual(inspector.predict(im).sum(), 200)

    def test_replay(self):
        old = {"x": {"a": [25, 0, 0]}}
        data = {"x": {"area": 100, "images": {"a": [0.5, 1, 1]}}}
        self.assertEqual(apply(old, data, "selective")["x"]["a"], [25, 25, 100])
        for bad in ({}, {"a": [1, 1, float("nan")]}):
            data["x"]["images"] = bad
            with self.assertRaises(ValueError):
                apply(old, data, "selective")
