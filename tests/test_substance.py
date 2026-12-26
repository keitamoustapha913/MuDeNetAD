import unittest

import numpy as np

from normal_parts.substance import strongest
from normal_parts.substance_results import combine, evaluate


class MaterialTest(unittest.TestCase):
    def test_strongest_ignores_covered_material(self):
        field = np.array([[1, 2, -1, 20, -1, 2]], dtype="f")
        area = field < 20
        score, mask = strongest(field, area, 1)
        self.assertEqual(score, 3)
        self.assertEqual(mask.tolist(), [[True, True, False, False, False, False]])
        self.assertFalse(strongest(-abs(field), area, 3)[1].any())

    def test_overlap_counts_both_true_and_false_pixels_once(self):
        self.assertEqual(combine([12, 5, 7], [12, 7, 9], [12, 3, 4]), [12, 9, 12])
        for bad in ([12, 3, 6], [12, 6, 6]):
            with self.assertRaises(ValueError):
                combine([12, 5, 7], [12, 7, 9], bad)

    def test_validation_limit_and_overlapping_growth(self):
        prior = {"a": [10, 0, 0], "b": [10, 2, 2], "c": [10, 2, 2]}
        data = {
            "limits": {"x": 4},
            "images": {
                k: {"x": [v, [10, 5, 6], [10, i, i]]}
                for k, v, i in [("a", 7, 0), ("b", 4, 2), ("c", 5, 1)]
            },
        }
        r = evaluate(prior, data)["x"]
        self.assertEqual(r["grow"], {"a": prior["a"], "b": prior["b"], "c": [10, 6, 7]})
        self.assertEqual(r["silent"]["a"], [10, 5, 6])
