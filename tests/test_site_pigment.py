import unittest

import numpy as np

from normal_parts.site_pigment import choose, estimate, simulate, variants


class PigmentTest(unittest.TestCase):
    def test_normal_limit_and_missing_warning(self):
        scores = [0.1, 0.2, 0.4, 0.9, 0.7]
        sizes = [12, 19, 24, 28, 40]
        self.assertIsNone(choose(scores, sizes, 6, 0))
        self.assertEqual(choose(scores, sizes, 5, 0), 3)
        self.assertEqual(choose(scores, sizes, 5, 32), 4)
        self.assertIsNone(choose(scores, sizes, 5, 41))

    def test_concentrated_response(self):
        self.assertEqual(
            choose([0.8, 0.9, 0.7, 0.5, 0.4], [12, 19, 24, 28, 40], 5, 60), 1
        )

    def test_training_repeatability(self):
        table = np.full((64, 64, 64), -2.0)
        table[32, 32, 32] = 4.0
        train = [np.full((96, 96, 3), 128, np.uint8)]
        a = simulate(train, table, 17, steps=6)
        b = simulate(train, table, 17, steps=6)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        mask = np.eye(16, dtype=bool)
        self.assertEqual(
            len(estimate(a, np.ones(mask.shape) * 4, mask)), len(variants(mask))
        )
