import unittest

import numpy as np

from normal_parts.tint_contrast import component, options
from normal_parts.tint_contrast_results import extend


class TintContrast(unittest.TestCase):
    def test_growth_requires_contact(self):
        rare = np.zeros((10, 20), "f")
        rare[2:4, 1:3] = 0.8
        score = np.zeros_like(rare)
        score[3, 2:7] = 1
        score[:, 10:] = 1
        (_, seed), (_, direct), (_, grown) = options(rare, score)
        self.assertEqual(seed.sum(), 4)
        self.assertEqual(direct.sum(), 100)
        self.assertEqual(grown.sum(), 8)
        self.assertFalse(grown[:, 10:].any())
        self.assertFalse(options(rare * 0, score)[2][1].any())

    def test_empty_and_competing_regions(self):
        field = np.zeros((8, 8), "f")
        self.assertEqual(component(field, 0.15)[0], 0)
        field[:2, :2] = 1
        field[4:7, 4:7] = 0.25
        mass, mask = component(field, 0.15)
        self.assertEqual(mass, 4)
        self.assertEqual(mask.sum(), 4)

    def test_recount_preserves_prior_and_rejects_impossible_growth(self):
        records = {
            "limits": [5, 8, 5],
            "images": {"a": [[7, 10, 7], 20, [[5, 10], [6, 12], [9, 16]]]},
        }
        self.assertEqual(extend({"a": (20, [[0, 0]])}, records)["a"][1][-1], [9, 16])
        self.assertEqual(extend({"a": (20, [[2, 5]])}, records)["a"][1][-1], [2, 5])
        records["images"]["a"][2][-1] = [4, 16]
        with self.assertRaises(ValueError):
            extend({"a": (20, [[0, 0]])}, records)
