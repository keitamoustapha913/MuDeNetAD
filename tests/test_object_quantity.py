import unittest

import numpy as np

from normal_parts.object_quantity import axes, best_split, footprint


class ObjectTest(unittest.TestCase):
    def test_inventory(self):
        rng = np.random.default_rng(42)
        x = np.stack([rng.permutation([-1, -1, 1, 1]) for _ in range(150)])[
            :, :, None
        ].astype("f")
        x = np.concatenate([x, rng.normal(size=x.shape)], axis=2)
        result = best_split(x[:100], x[100:])
        self.assertIsNotNone(result)
        agreement, _, i, axis, cut = result
        self.assertEqual(agreement, 1)
        self.assertEqual(i, 2)
        self.assertNotEqual(int((np.ones((4, 2)) @ axis < cut).sum()), i)

    def test_no_variation(self):
        a = np.ones((5, 4, 10))
        self.assertEqual(axes(a).shape, (10, 0))
        self.assertIsNone(best_split(a, a))

    def test_spatial_support(self):
        p = np.array([[[4, 4], [12, 4]], [[4, 12], [12, 12]]])
        a = footprint(p, (20, 20), 2)
        self.assertTrue(a[8, 8])
        self.assertTrue(a[2, 4])
        self.assertFalse(a[1, 4])
