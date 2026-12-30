import unittest

import numpy as np

from normal_parts import extent_sets
from normal_parts.mobile_partners import outline, relation, width
from normal_parts.mobile_partners_results import compare


class TestPartners(unittest.TestCase):
    def test_requires_freely_rotating_pairs(self):
        def sample(angle):
            return np.array(
                [
                    [size, 15, x, 120, angle, level]
                    for size, x in ((100, 100), (150, 300))
                    for level in (70, 90, 110)
                ]
            )

        self.assertIsNone(relation([sample(0)] * 16))
        sizes, n = relation([sample(i * np.pi / 16) for i in range(16)])
        np.testing.assert_array_equal(sizes, [100, 150])
        self.assertEqual(n, 16)

    def test_empty_proposals(self):
        self.assertIsNone(relation([np.empty((0, 6))] * 20))

    def test_excess_and_missing_tips(self):
        image = np.zeros((220, 340, 3), "B")
        for size in (100, 150):
            rows = np.array([[size, 20, 40 + size / 2, y, 0, 85] for y in (50, 150)])
            view = extent_sets.crops(image, rows, 100)
            mask = outline(
                view, [0, 2], np.array([100, 150]), 20, image.shape[:2], [1, 0, 1, 0]
            )
            self.assertTrue(mask[50, 160] and mask[150, 160])
            self.assertFalse(mask[50, 80] or mask[150, 210])

    def test_profile(self):
        x = np.zeros((2, 19, 57))
        x[:, 7:12] = 0.35
        x[:, 8:11] = 1
        view = (np.array([[120], [120]]), None, None, x)
        self.assertEqual(width([view], np.array([120, 180])), (15, 25))

    def test_keep_existing_alarms(self):
        base = {"a": (7, [[0, 0]]), "b": (7, [[2, 4]])}
        fit = {
            "limit": 2,
            "images": {k: [3, 7, [[5, 8], [4, 5], [6, 9]]] for k in base},
        }
        record = {
            "core": 10,
            "width": 20,
            "sizes": [100, 150],
            "paired": 15,
            "total": 20,
            "42": fit,
        }
        rows = compare(base, record, 42)
        self.assertEqual(rows["a"][1][-1], [6, 9])
        self.assertEqual(rows["b"][1], [[2, 4]] * 4)
        self.assertEqual(compare(base, None, 7)["a"][1][-1], [0, 0])
        fit["limit"] = 3
        with self.assertRaises(ValueError):
            compare(base, record, 42)
