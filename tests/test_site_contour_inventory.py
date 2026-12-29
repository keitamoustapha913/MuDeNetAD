import unittest

import numpy as np

from normal_parts import site_contour_inventory as ci


class ContourInventoryTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [
                [size, 10, 100, size, angle, level]
                for size in (60, 90)
                for angle, level in [(0, 32), (np.pi, 44), (0, 56)]
            ]
        )
        self.lines = np.zeros((2, 12, 12), "B")
        self.lines[0, 2, :] = 1
        self.rest = np.zeros((6, 6), bool)
        self.rest[4, :] = True
        self.masks = np.zeros((2, 2, 12, 12), "B")
        self.masks[0, 0, 8, :] = self.masks[1, 0, 2, :] = 1
        self.limits = np.array([6, 9]), 1, 0

    def test_reverse_direction_counts_as_same_object(self):
        pair = ci.locate(self.rows, [60, 90])
        np.testing.assert_allclose(pair[0], [[70, 60], [130, 60]])

    def test_one_level_or_scattered_locations_abstain(self):
        rows = self.rows.copy()
        rows[:, 5] = 32
        self.assertIsNone(ci.locate(rows, [60, 90]))
        self.rows[0, 2] += 20
        self.assertIsNone(ci.locate(self.rows, [60, 90]))

    def test_clearance_prevents_dismissing_merged_parts(self):
        changes = ci.review((0, 0, self.rest, self.lines), 10, 2, None, None)
        self.assertEqual(list(changes), ["pair_only"])

    def test_clear_when_all_material_accounted_for(self):
        changes = ci.review((6, 4, self.rest, self.lines), 6, 2, None, None)
        self.assertFalse(changes["duplicates"].any())

    def test_repeated_length_highlights_both_members(self):
        def templates():
            return None, np.array([6, 6]), self.masks, None

        changes = ci.review((6, 4, self.rest, self.lines), 5, 2, templates, self.limits)
        self.assertNotIn("explained", changes)
        np.testing.assert_array_equal(changes["duplicates"], self.masks[:, 0].max(0))

    def test_unmatched_residue_preserves_prior(self):
        for ends in [[6, 9], [9, 9], [9, 6]]:
            self.assertIsNone(
                ci.duplicate(
                    np.array(ends), self.masks, self.limits, self.rest, self.lines
                )
            )

    def test_no_inventory_needs_no_data(self):
        output = ci.extend(None, {7: {"learned": [1]}}, {}, {}, {})
        self.assertEqual(output[7], {k: [1] for k in ci.METHODS})

    def test_contour_partner_recovers_unmatched_member(self):
        mask = ci.contour_partner(
            np.array([6]), self.masks[:1], self.limits, self.rest, self.lines
        )
        self.assertTrue(mask[2].all() and mask[8].all())
        self.assertFalse(mask[11].any())

    def test_same_object_cannot_be_its_own_partner(self):
        self.lines[0] = self.masks[0, 0]
        self.assertIsNone(
            ci.contour_partner(
                np.array([6]), self.masks[:1], self.limits, self.rest, self.lines
            )
        )
