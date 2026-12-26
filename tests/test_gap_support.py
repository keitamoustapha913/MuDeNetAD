import unittest

import numpy as np

from normal_parts.gap_practice import descriptors
from normal_parts.gap_support import supported
from normal_parts.gap_support_results import replay


class SupportTests(unittest.TestCase):
    def test_support_trims_without_adding_pixels(self):
        old = np.zeros((30, 30), bool)
        old[10, :] = True
        seed = np.zeros_like(old)
        seed[10, 15] = True
        self.assertEqual(supported(old, ~np.ones_like(old), [4]), {})
        masks = supported(old, seed, [4, 8])
        self.assertEqual(masks["4"].sum(), 9)
        self.assertEqual(masks["8"].sum(), 17)
        self.assertFalse((masks["8"] & ~old).any())

    def test_compare_local_neighborhoods(self):
        field = np.zeros((80, 80), "f")
        field[10:30, 10:30] = 2
        field[60, 60] = 2
        sample = np.zeros_like(field, bool)
        sample[20, 20] = sample[60, 60] = True
        rows = descriptors(field, field * 0, sample)
        self.assertEqual(rows.shape, (2, 11))
        self.assertEqual(rows[0, 0], rows[1, 0])
        self.assertGreater(rows[0, 2], rows[1, 2])

    def test_check_nested_candidates(self):
        old = {"x": [10, 7, 18]}
        data = {"x": {f"a_{w}": [10, 6, 9] for w in (4, 8, 12, 16)}}
        self.assertEqual(replay(old, data, ["a"])["a_8"]["x"], [10, 6, 9])
        data["x"]["a_12"] = [10, 4, 8]
        with self.assertRaises(ValueError):
            replay(old, data, ["a"])

    def test_control_counts_misses_and_rejects_larger_masks(self):
        from normal_parts.gap_control_results import summarize

        rows = [
            {
                key: [40, 0, 0]
                for key in ("original", "fixed", "balanced", "retain95", "retain99")
            }
            for _ in range(120)
        ]
        rows[0]["original"] = [40, 31, 44]
        rows[0]["retain95"] = [40, 31, 32]
        report = summarize(rows)
        self.assertEqual(report["retain95"]["misses"], 119)
        self.assertGreater(report["retain95"]["pooled"], report["original"]["pooled"])
        rows[0]["retain95"] = [40, 32, 32]
        with self.assertRaises(ValueError):
            summarize(rows)
