import unittest

import numpy as np

from normal_parts.conserved import Conserved, directions, ratio, support


class TestConserved(unittest.TestCase):
    def test_mobile(self):
        def samples(seed):
            rng = np.random.default_rng(seed)
            x = rng.random((64, 1024, 2)).astype("f") * 0.001
            x[np.arange(64), rng.integers(1024, size=64), 0] += 1
            x[:, :, 1] = rng.random((64, 1024))
            return x

        x, y = samples(4), samples(9)
        axes = directions(x)
        self.assertLess(ratio(y, axes)[0], 0.01)
        model = Conserved(x, y)
        missing = y[0].copy()
        missing[:, 0] = 0
        self.assertIn("support1", model.predict(missing, (128, 160)))
        self.assertNotIn("support1", model.predict(y[0], (128, 160)))

    def test_spatial_support(self):
        a = np.zeros((32, 32))
        self.assertFalse(support(a).any())
        a[5:25:19, 5:25:19] = 1
        mask = support(a)
        self.assertTrue(mask[16, 16])
        self.assertFalse(mask[2, 1])

    def test_constant(self):
        x = np.ones((5, 1024, 3), "f")
        model = Conserved(x, x)
        self.assertEqual(model.predict(x[0], (40, 40)), {})
