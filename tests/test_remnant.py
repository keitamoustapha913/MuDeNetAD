import unittest

import numpy as np

from normal_parts.remnant import Remnant, choose, kernels, largest


class RemnantTest(unittest.TestCase):
    def test_limit(self):
        limits = {"bright": 4, "fine": 10}
        self.assertIsNone(choose(limits, {"bright": 4, "fine": 15}))
        self.assertEqual(choose(limits, {"bright": 4, "fine": 16}), "fine")
        self.assertEqual(choose(limits, {"bright": 5, "fine": 16}), "bright")

    def test_uniform_surface(self):
        for pair in kernels(80 / 18):
            for k in pair:
                self.assertAlmostEqual(float(k.sum()), 0, places=6)

    def test_connected(self):
        m = np.zeros((10, 10), bool)
        self.assertFalse(largest(m).any())
        m[0, 0] = True
        m[-2:, -2:] = True
        self.assertEqual(largest(m).sum(), 4)

    def test_no_motifs(self):
        self.assertIsNone(Remnant.learn(None, [], []))
