import unittest

import numpy as np
import torch
from scipy.ndimage import label

from normal_parts.block_extent import features, fit, neighborhood, predict, simulate
from normal_parts.block_extent_results import replay, report
from normal_parts.extent_mass_results import read


class ExtentTest(unittest.TestCase):
    def test_connected(self):
        photo = np.zeros((16, 16, 6))
        photo[:, :8] = 100.0
        mask = neighborhood(photo, 3, 68)
        self.assertEqual(label(mask)[1], 1)
        self.assertFalse(mask[:, 8:].any())
        self.assertEqual(mask.sum(), 68)

    def test_simulation(self):
        photos = np.random.default_rng(42).normal(size=(20, 16, 16, 6))
        changed, mask = simulate(photos, 7)
        np.testing.assert_array_equal(np.any(changed != photos, axis=-1), mask.numpy())
        np.testing.assert_array_equal(changed, simulate(photos, 7)[0])

    def test_repeat(self):
        x = torch.zeros((3, 4, 16, 16))
        y = torch.zeros((3, 16, 16))
        self.assertTrue(features(x).isfinite().all())
        a, b = [predict(fit([(x, y)], 7, steps=2), x) for _ in range(2)]
        np.testing.assert_array_equal(a, b)

    def test_replay(self):
        d = read("block_extent")
        prior = read("block_joint")
        for s in ("42", "7"):
            for method in ("old", "wide", "prob", "square", "region", "transfer"):
                _, stats = report(replay(d, prior, method, s))
                self.assertEqual(stats["logical_anomalies"][3], 32 if s == "42" else 30)
        del d["screw_bag"][next(iter(d["screw_bag"]))]
        with self.assertRaises(ValueError):
            replay(d, prior, "old", "42")
