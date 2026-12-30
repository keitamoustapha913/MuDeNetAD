import unittest

import numpy as np

from normal_parts.variant_detail import residual
from normal_parts.variant_detail_results import extend


class VariantDetail(unittest.TestCase):
    def test_center_and_margin(self):
        p = np.full((40, 50, 3), 100, "B")
        ref = np.full((21, 21, 3), 100, "B")
        p[25, 22, 1] = 20
        p[15, 12] = 0
        z = residual(p, (22, 25), ref, np.zeros_like(ref, dtype=float))
        self.assertEqual(z[10, 10], 8)
        self.assertEqual(z[0, 0], 0)
        self.assertEqual(np.count_nonzero(z), 1)
        self.assertLess(residual(p, (22, 25), ref, np.full_like(ref, 20))[10, 10], 3)

    def test_replay(self):
        base = {"k": (10, [[5, 18]])}
        rec = {
            "limit": 4,
            "spread": [1, 2],
            "strength": 0.7,
            "images": {"k": ["detail", 10, [[5, 9], [7, 10]]]},
        }
        self.assertEqual(extend(base, rec)["k"][1][2:], [[7, 10], [5, 18], [7, 10]])
        rec["images"]["k"][0] = "frame"
        self.assertEqual(extend(base, rec)["k"][1][2:], [[5, 18], [7, 10], [7, 10]])
        self.assertEqual(extend(base, None)["k"][1][-1], [5, 18])
        for i, v in enumerate(["unknown", 12, [[0, 5], [9, 7]]]):
            row = rec["images"]["k"].copy()
            row[i] = v
            with self.assertRaises(ValueError):
                extend(base, {**rec, "images": {"k": row}})
