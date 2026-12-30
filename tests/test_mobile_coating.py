import unittest

import numpy as np

from normal_parts.mobile_chroma_results import extend
from normal_parts.mobile_coating import coverage, strip, strongest, transform


class TestCoating(unittest.TestCase):
    def test_require_three_levels_for_one_channel_order(self):
        ref = np.full((6, 6), 0.25)
        values = ref.copy()
        values[:, :2] = 0.75
        self.assertEqual(strongest(values, ref)[0], 1)
        values[-1, 2] = 0.5
        score, order = strongest(values, ref)
        self.assertGreater(score, 1.05)
        self.assertEqual(order, (2, 1, 0))

    def test_channel_symmetry(self):
        z = np.zeros((55, 165, 3), "B")
        z[15:40, 65:100] = [205, 195, 185]
        for j in range(3):
            values = coverage(np.roll(z, j, axis=2))
            self.assertEqual(values.shape, (6, 6))
            self.assertEqual(strongest(values, np.zeros_like(values))[1][0], j)
        z.fill(200)
        self.assertFalse(coverage(z).any())

    def test_alignment(self):
        im = np.zeros((200, 200), "B")
        p = np.array([100, 100])
        d = np.array([0, -1])
        im[80, 100] = 1
        z = strip(im, p, d, 57)
        y, x = np.argwhere(z)[0]
        np.testing.assert_array_equal(transform(p, d, 57) @ [x, y, 1], [100, 80])

    def test_neighborhood_can_remove_isolated_votes(self):
        record = {
            "samples": 30,
            "limit": 1.05,
            "images": {"a": [2, 8, [[4, 9], [3, 5], [4, 6], [3, 4]]]},
        }
        base = {"a": (8, [[0, 0]])}
        with self.assertRaises(ValueError):
            extend(base, record, 42)
        self.assertEqual(extend(base, record, 42, convex=False)["a"][1][-1], [3, 4])
