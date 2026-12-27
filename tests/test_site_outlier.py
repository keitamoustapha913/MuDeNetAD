import unittest

import numpy as np

from normal_parts.site_outlier import guards, measure, select


class OutlierTest(unittest.TestCase):
    def test_strong_local_change(self):
        x = np.zeros((8, 8, 8, 3), "f")
        q = x[:5].copy()
        q[3, 3:5, 3:5] = 8
        mask = np.ones((8, 8), bool)
        f = measure(x, q, 3, 42, [mask])
        self.assertGreater(f[0].max(), 1)
        self.assertEqual(f[1].max(), 0)
        np.testing.assert_array_equal(f[0], measure(x, q[:4], 3, 42, [mask])[0])
        with self.assertRaises(ValueError):
            measure(x, q, 0, 42, [mask])

    def test_blank_and_existing_warnings(self):
        self.assertFalse(select(1.1, 50, 0, 500, False, False))
        self.assertTrue(select(1.2, 50, 0, 500, False, False))
        self.assertTrue(select(1.1, 50, 180, 500, False, False))
        for spread, prior, imbalance, transfer in [
            (60, 180, False, False),
            (1, 50, False, False),
            (1, 180, True, False),
            (1, 180, False, True),
        ]:
            self.assertFalse(select(2, spread, prior, 500, imbalance, transfer))
        with self.assertRaises(ValueError):
            select(1, 1, 1, 1, False, False, "invalid")

    def test_direction_and_relative_imbalance(self):
        matrix = np.array([[[5.0, 4], [0, 0]], [[5, 5], [0, 0]]])
        other = matrix.copy()
        other[0, 0, 1] = 1
        seeds = ("42", "7")
        r = {s: [3, [[1.5, 2], [1.5, 2]]] for s in seeds}
        r["stats"] = {s: [0.1, 0.9] for s in seeds}
        active, flow = guards(
            [r], dict(zip(seeds, [matrix, other], strict=True)), [1.2, 1.7]
        )
        np.testing.assert_array_equal(active, [True, False])
        np.testing.assert_array_equal(flow, [False, True])
