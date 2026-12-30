import unittest

import numpy as np

from normal_parts.region_mixture import hue_pair, masks
from normal_parts.region_mixture_results import extend


class RegionMixture(unittest.TestCase):
    def test_hue_wrap(self):
        pair = hue_pair(np.array([[[0, 0.01, 1], [0.01, 0, 1], [1, 0, 0]]], dtype="f"))[
            0
        ]
        self.assertLess(np.linalg.norm(pair[0] - pair[1]), 0.03)
        self.assertGreater(np.linalg.norm(pair[0] - pair[2]), 1)

    def test_outline_follows_nearby_material(self):
        labels = np.zeros((10, 12), int)
        labels[:, 2:5] = 1
        field = np.zeros((*labels.shape, 2), "f")
        field[:, 4:6, 1] = 1
        field[:, 10, 1] = 1
        uniform, weighted, outline = masks(labels, field, [[], [1]], labels.shape)
        self.assertFalse(uniform.any())
        np.testing.assert_array_equal(weighted, labels == 1)
        self.assertEqual(outline.sum(), 20)
        self.assertTrue(outline[:, 4:6].all())

    def test_only_fill_empty_and_validate_outline(self):
        base = {"a": (10, [[0, 0]]), "b": (10, [[2, 5]])}
        prior = {"areas": [40, 56]}
        row = [10, [[1], [1]], [[4, 8], [4, 8], [5, 7]]]
        record = dict(prior, limits=[[[0.02] * 4] * 2], images={"a": row, "b": row})
        result = extend(base, prior, record)
        self.assertEqual(result["a"][1][-1], [5, 7])
        self.assertEqual(result["b"][1], [[2, 5]] * 4)
        row[1][1] = []
        row[2][1] = [0, 0]
        with self.assertRaises(ValueError):
            extend(base, prior, record)
