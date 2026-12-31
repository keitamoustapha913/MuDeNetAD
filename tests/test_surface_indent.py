import unittest

import numpy as np

from normal_parts.surface_indent import candidates, damage
from normal_parts.surface_indent_results import compare


class SurfaceTests(unittest.TestCase):
    def test_simulation_is_local_and_repeatable(self):
        image = np.full((80, 80, 3), 125, np.uint8)
        a, m = damage(image, image, np.random.default_rng(42))
        b, n = damage(image, image, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(m, n)
        self.assertTrue(0 < m.sum() < m.size)
        self.assertTrue(a.min() < 125 < a.max())
        self.assertTrue((image == 125).all())

    def test_equal_peaks_keep_empty_masks(self):
        fields = [np.ones((32, 32), "f")] * 6
        self.assertEqual(list(candidates(fields, np.ones(6))), [None, None])

    def test_peak_selects_connected_outline(self):
        f = np.full((50, 50), -5, "f")
        f[10:30, 10:30] = -1
        f[15:20, 15:20] = 4
        f[45:, 45:] = 3
        pair, other = candidates([f] * 6, np.array([1] * 3 + [5] * 3))
        self.assertIsNone(other)
        self.assertTrue(pair[0][17, 17])
        self.assertFalse(pair[1][49, 49])
        self.assertTrue(pair[0].sum() < pair[1].sum())
        self.assertTrue((pair[0] <= pair[1]).all())

    def setUp(self):
        self.base = {"a": (10, [[0, 0]]), "b": (10, [[1, 4]])}
        self.pair = [[2, 5], [4, 9]]
        row = [10, [2, 0, 0, 0, 0, 0], [self.pair, None]]
        self.record = {"42": {"limits": [1] * 6, "images": {"a": row, "b": row}}}

    def audit(self):
        return compare(
            self.base, self.record, self.record, {"13": self.record["42"]}, 42
        )

    def test_only_empty_predictions_change(self):
        rows = self.audit()
        self.assertEqual(rows["a"][1][1:3], self.pair)
        self.assertTrue(all(v == [1, 4] for v in rows["b"][1]))

    def test_reject_inconsistent_threshold(self):
        self.record["42"]["limits"][0] = 2
        with self.assertRaises(ValueError):
            self.audit()

    def test_wider_mask_cannot_lose_false_pixels(self):
        self.pair[1] = [4, 6]
        with self.assertRaises(ValueError):
            self.audit()

    def test_require_matched_eligibility(self):
        with self.assertRaises(ValueError):
            compare(self.base, None, self.record, None, 42)

    def test_partner_confirms_photo_without_replacing_primary_outline(self):
        def proposal(area):
            return {
                "limits": [1] * 6,
                "images": {"a": [10, [0] * 5 + [2], [None, [[1, area], [1, area]]]]},
            }

        partner = {"13": proposal(12)}
        plain = {"42": {"limits": [1] * 6, "images": {}}}
        masks = compare(self.base, plain, {"42": proposal(8)}, partner, 42)["a"][1]
        self.assertEqual(masks[-3:-1], [[0, 0], [1, 8]])

        self.assertEqual(masks[-1], [1, 8])
        masks = compare(
            self.base,
            {"42": proposal(13)},
            {"42": proposal(8)},
            {"13": plain["42"]},
            42,
        )["a"][1]
        self.assertEqual(masks[-2:], [[0, 0], [1, 13]])
