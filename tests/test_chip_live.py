import unittest
from itertools import pairwise

import numpy as np

from context_chip_live import boundaries
from context_chip_live_audit import checked, error_budget


class ChipLiveTest(unittest.TestCase):
    def test_nested(self):
        image = np.zeros((20, 20), bool)
        image[4:14, 3:16] = True
        variants = boundaries(image)
        ordered = [variants[i] for i in (3, 1, 0, 2, 4)]
        self.assertTrue(all((a <= b).all() for a, b in pairwise(ordered)))
        self.assertEqual(int(variants[0].sum()), 130)
        self.assertFalse(any(mask.any() for mask in boundaries(np.zeros_like(image))))

    def test_route_and_area(self):
        prior = {"a": ["direction", [10, 0, 5]]}
        alerts = {"a": [10, 5, 7]}
        variants = [[10, 5, 7], [10, 4, 5], [10, 7, 10], [10, 2, 2], [10, 10, 20]]
        data = {"a": ["chip", variants]}
        self.assertEqual(checked(data, prior, alerts), {"a": ["chip", [10, 5, 7]]})
        with self.assertRaises(ValueError):
            checked({"a": ["direction", variants]}, prior, alerts)
        variants[1] = [10, 2, 5]
        with self.assertRaises(ValueError):
            checked(data, prior, alerts)

    def test_budget(self):
        rows = {
            "structural_anomalies/a": ["chip", [20, 7, 11]],
            "structural_anomalies/b": ["chip", [10, 0, 0]],
            "good/c": ["clear", [0, 0, 0]],
        }
        self.assertEqual(error_budget(rows), {"chip": [2, 1, 4, 23]})

    def test_ceiling(self):
        from context_chip_live_audit import rescue_ceiling

        rows = {
            "good/0": ["clear", [0, 0, 0]],
            "logical_anomalies/0": ["cells", [20, 20, 20]],
            "structural_anomalies/0": ["clear", [10, 0, 0]],
            "structural_anomalies/1": ["cells", [10, 5, 10]],
        }
        self.assertAlmostEqual(rescue_ceiling(rows), 75.0)
        self.assertEqual(rows["structural_anomalies/0"][1], [10, 0, 0])
