import unittest

import numpy as np

from normal_parts.site_bend import features, fit, simulate
from normal_parts.site_bend_results import apply


class BendTest(unittest.TestCase):
    def test_synthetic_examples(self):
        im = np.zeros((48, 48), "f")
        im[23:26, 8:40] = 100
        broken, gap = simulate(im, np.random.default_rng(42), True)
        np.testing.assert_array_equal(gap > 0, broken != im)
        warped, area = simulate(im, np.random.default_rng(42))
        self.assertTrue(((warped > 50) & (im == 0) & (area > 0)).any())
        self.assertTrue(((im > 50) & (warped == 0) & (area > 0)).any())

    def test_model_output(self):
        x = np.ones((2, 48, 48), "f")
        net = fit((x, x), 42, steps=1)
        self.assertEqual(net(features(x)).shape, (2, 2, 12, 12))

    def test_alarm_needs_both(self):
        prior = {"n": {"k": [100, 3, 10]}}
        rec = {"42": [8, [1, 5], [52, 64], [4, 20]], "7": [2, [1, 3], [51, 66], [6, 9]]}
        data = {"n": {"limits": {"42": 2, "7": 2}, "rows": {"k": rec}}}
        self.assertEqual(apply(prior, data, "42", agree=True), prior)
        self.assertEqual(apply(prior, data, "42")["n"]["k"], [100, 52, 64])
        self.assertEqual(apply(prior, data, "7"), prior)
        data["n"]["limits"].pop("42")
        self.assertEqual(apply(prior, data, "42"), prior)
        data["n"]["limits"]["42"] = 2
        rec["7"][0] = 3
        self.assertEqual(apply(prior, data, "42", agree=True)["n"]["k"], [100, 52, 64])
        self.assertEqual(apply(prior, data, "7", agree=True)["n"]["k"], [100, 51, 66])
