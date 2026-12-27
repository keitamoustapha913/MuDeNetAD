import unittest

import numpy as np

from normal_parts.site_shade import decide, movement


class ScaleTest(unittest.TestCase):
    def test_require_joint_direction(self):
        scores = np.array([[[99, 8], [6, 10]], [[99, 1], [4, 10]]])
        self.assertEqual(movement(scores), ((1, 0), 4, 1))
        self.assertEqual(scores[0, 0, 0], 99)
        for bad in (scores[:1], scores[:, :, :1], scores * np.inf):
            with self.assertRaises(ValueError):
                movement(bad)

    def test_expansion(self):
        def choose(reverse=0.2, joint=150, width=50, method="joint"):
            return decide(
                100, 800, [2, 1.5], [width, 40], True, 6, reverse, joint, method
            )

        self.assertEqual(choose(), "pair")
        self.assertIsNone(choose(reverse=0))
        self.assertIsNone(choose(joint=200))
        self.assertIsNone(choose(width=70))
        self.assertEqual(choose(width=70, method="unguarded"), "pair")
        self.assertIsNone(choose(method="shrink"))

    def test_shrink(self):
        def choose(active=True, peaks=(1.5, 1.2), size=100, strong=2):
            return decide(size, 600, peaks, [15, 20], active, strong, -1, 125)

        self.assertEqual(choose(), "patch")
        self.assertEqual(choose(False, (0.8, 1.3)), "core")
        self.assertIsNone(choose(peaks=(0.8, 1.3)))
        self.assertIsNone(choose(strong=1))
        self.assertIsNone(choose(size=0))
        self.assertIsNone(choose(size=75))
