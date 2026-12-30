import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_gap_mass as gap


class GapTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[1, 2, 2, 2], [7, 2, 2, 2]])
        self.fg = np.zeros((6, 5, 9), dtype="B")
        self.fg[:, 2, 2:6] = 255
        self.fg[2, 1, 2:6] = 255
        self.fg[3] = 0
        self.fg[4, :3, 2:6] = 255
        self.fg[5] = self.fg[2]

    def test_only_separated_pairs_qualify(self):
        self.assertEqual(gap.gap(self.ref[::-1]), (0, 2, 6))
        self.assertIsNone(gap.gap(self.ref[:1]))
        self.assertIsNone(gap.gap(np.tile(self.ref, (2, 1))))
        self.assertIsNone(gap.gap(np.repeat(self.ref[:1], 2, axis=0)))

    def test_missing_extra_and_healthy_extreme(self):
        result = gap.span_predictions(self.fg, 2, 6, 2, 1)
        self.assertEqual(result[0, 0].sum(), 20)
        np.testing.assert_array_equal(result[0, -1], self.fg[0] > 0)
        np.testing.assert_array_equal(result[1, -1], self.fg[4] > 0)
        self.assertFalse(result[2].any())

    def test_vertical_pair_preserves_an_existing_warning(self):
        images = self.fg.transpose(0, 2, 1)
        mask = np.zeros_like(images[3:], bool)
        mask[1, 0, 0] = True
        with patch.object(gap.BorderResponse, "learn", return_value=lambda im: im):
            output = gap.compare(
                mask, self.ref[:, [1, 0, 3, 2]], images[:2], images[2:3], images[3:], 42
            )
        np.testing.assert_array_equal(output[:, 0], mask)
        np.testing.assert_array_equal(output[0, -1], images[0] > 0)
        self.assertTrue((output[1] == mask[1]).all())

    def test_partial_loss_excludes_visible_material(self):
        self.fg[3, 2, 2] = 255
        result = gap.span_predictions(self.fg, 2, 6, 2, 1)
        self.assertTrue(result[0, -2, 2, 2])
        self.assertFalse(result[0, -1, 2, 2])
        self.assertEqual(result[0, -1].sum(), 3)
