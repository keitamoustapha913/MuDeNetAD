import unittest

import numpy as np

from normal_parts.extent_sets import crops
from normal_parts.mobile_truncated import masks, measure, projection


class TestTruncated(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((220, 260, 3), "B")
        self.sizes = np.array([100.0, 150.0])
        self.rows = np.array([[75, 18, 70, 50, 0.0, 100], [75, 18, 70, 160, 0, 100]])
        self.empty = np.empty((0, 6))

    def predict(self, rows, weights, partner=None):
        return masks(
            self.image,
            self.empty if partner is None else partner,
            crops(self.image, rows, 100),
            np.array(weights, dtype="f"),
            self.sizes,
            20.0,
            2.0,
        )

    def test_reverse_view_is_not_a_second_fragment(self):
        control, partner, aligned, _ = self.predict(self.rows[:1], [9, 8])
        np.testing.assert_array_equal(control, partner)
        np.testing.assert_array_equal(control, aligned)
        self.assertTrue(control[50, 120])
        self.assertFalse(control[50, 150] or control[50, 20])

    def test_longer_missing_section_with_short_partner(self):
        control, partner, _, _ = self.predict(
            self.rows[:1], [9, -8], np.array([[100, 20, 110, 170, 0, 100]])
        )
        self.assertFalse(control[50, 160])
        self.assertTrue(partner[50, 160])
        self.assertFalse(partner[50, 80])

    def test_distinct_short_fragments(self):
        _, partner, _, _ = self.predict(self.rows, [9, -8, 8, -9])
        self.assertTrue(partner[50, 160] and partner[160, 160])
        self.assertFalse(partner[100, 160])

    def test_empty_and_normal_pairs_abstain(self):
        empty = crops(self.image, self.empty, 100)
        self.assertEqual(measure(self.empty, empty, None, self.sizes, 20), (0, None))
        normal = np.array(
            [
                [length, 18, 130, y, 0, t]
                for length, y in ((100, 50), (150, 160))
                for t in (64, 96, 128)
            ]
        )
        self.assertEqual(
            measure(normal, crops(self.image, self.rows, 100), None, self.sizes, 20),
            (0, None),
        )

    def test_projection_is_rotation_equivariant(self):
        row = np.array([[75, 18, 70, 80, np.pi / 2, 100]])
        m = projection(crops(self.image, row, 100), [0], 150, 20, self.image.shape[:2])
        self.assertTrue(m[150, 70])
        self.assertFalse(m[80, 70] or m[150, 110])

    def test_extra_piece_is_not_extended(self):
        rows = np.array(
            [
                [length, 18, 130, y, 0, t]
                for length, y in ((100, 120), (150, 180))
                for t in (64, 96)
            ]
        )
        self.image[44:56, 34:107] = 220
        _, _, aligned, inventory = self.predict(self.rows[:1], [9, -9], rows)
        self.assertTrue(aligned[50, 120])
        self.assertFalse(inventory[50, 120])
        self.assertTrue(inventory[50, 80])
        self.assertFalse(inventory[120, 130])

    def test_overlapping_contours_do_not_prove_a_surplus(self):
        rows = np.array(
            [
                [length, 18, x, y, 0, t]
                for length, x, y in ((100, 70, 50), (150, 130, 180))
                for t in (64, 96)
            ]
        )
        _, _, aligned, inventory = self.predict(self.rows[:1], [9, -9], rows)
        np.testing.assert_array_equal(aligned, inventory)

    def test_adjacent_complete_parts_more_than_one_width_apart(self):
        rows = np.array(
            [
                [length, 18, 130, y, 0, t]
                for length, y in ((100, 120), (150, 150))
                for t in (64, 96)
            ]
        )
        self.image[44:56, 34:107] = 220
        _, _, _, inventory = self.predict(self.rows[:1], [9, -8], rows)
        self.assertTrue(inventory[50, 80])
        self.assertFalse(inventory[50, 120])
