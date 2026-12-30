import unittest

import numpy as np

from normal_parts.variant_visibility import distance, widths
from normal_parts.variant_visibility_results import extend


class VariantVisibility(unittest.TestCase):
    def test_extent_bridges_gaps(self):
        means = np.zeros((2, 3, 7, 3))
        means[1, 0, [1, 5], 0] = 150
        means[1, 1, 3, 1] = 100
        np.testing.assert_array_equal(widths(means), [5, 1, 0])

    def test_nearest_material_per_region(self):
        means = np.zeros((2, 3, 3))
        means[1] = 100
        colors = means[:1].copy()
        colors[0, 1] = 100
        colors[0, 2] = 40
        np.testing.assert_allclose(
            distance(colors, means, np.zeros_like(means)), [[0, 0, 10]]
        )

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {
            "limits": [2, 1, 1],
            "chroma": 10,
            "images": {"k": [[3, 4, 5], 40, 10, [[8, 15], [7, 10]]]},
        }
        self.assertEqual(extend(base, rec)["k"][1][-1], [7, 10])
        self.assertEqual(extend(base, None)["k"][1][-1], [5, 18])
        for i, v in enumerate([[2, 3, 4], 10, 12, [[5, 12], [7, 9]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
