import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_attachment_offsets as offsets


class AttachmentTests(unittest.TestCase):
    def test_strict_healthy_bounds(self):
        actual = offsets.outside(np.array([1, 4, 0, 1, 3, 4, 5]), 2)
        np.testing.assert_array_equal(actual, [True, False, False, False, True])

    def test_regression_ignores_test_distribution(self):
        x = np.linspace(-10, 10, 40, dtype="f")
        pairs = np.column_stack([x, 2 * x + 1])
        changed = pairs.copy()
        changed[-1, 1] += 20
        a = offsets.errors(pairs, 32, 42)
        b = offsets.errors(changed, 32, 42)
        np.testing.assert_array_equal(a[:-1], b[:-1])
        self.assertAlmostEqual(float(b[-1] - a[-1]), -20, places=4)

    def test_only_complete_pairs_trigger_and_orientation_is_restored(self):
        images = np.zeros((8, 128, 128, 3), np.uint8)
        sizes = np.full((8, 2), 24)
        sizes[-1, 1] = 0
        rows = np.zeros((8, 2, 5))
        rows[:, :, 0] = np.array(
            [[1, 1], [2, 2], [0, 0], [4, 4], [2, 2], [4, -3], [4, -3], [4, -3]]
        )
        rows[:, :, 1:] = [[50, 30, 8, 90], [60, 90, 8, 90]]
        rows[6, 0, 4] = 20
        with (
            patch.object(offsets, "gap", return_value=(1, 35, 85)),
            patch.object(offsets, "measure", return_value=(1, sizes, rows)),
            patch.object(offsets, "errors", return_value=rows[:, 0, 0] - rows[:, 1, 0]),
        ):
            masks = offsets.compare(images, None, 3, 2, 42)
        self.assertTrue(masks[0, :, 32, 50].all())
        self.assertFalse(masks[0, :, 50, 32].any())
        self.assertTrue(masks[1, 1].any())
        self.assertFalse(masks[1, 2].any())
        self.assertFalse(masks[2].any())
