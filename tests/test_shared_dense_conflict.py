import unittest

import numpy as np

from normal_parts.shared_dense_conflict import compare, gain, highlight


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.blank = np.zeros((220, 320), bool)
        self.tile = self.blank.copy()
        self.tile[8:24, 32:48] = True
        self.rows = np.tile(
            np.array([[6, 7, -4, 90, 50, 180, 14], [6, 7, 3, 15, 50, 0, 14]], float),
            (3, 1, 1),
        )
        self.angles = self.rows[:, :, 5].copy()
        self.lengths = np.array([[76, 50], [76, 50], [76, 76]])
        self.sizes = np.array([57, 83])

    def check(self, old, coarse, updated):
        return compare(
            [old],
            [coarse],
            [updated],
            self.rows,
            self.angles,
            self.lengths,
            self.sizes,
            14,
            2,
        )

    def test_overlap_conflict_requires_exact_original(self):
        old = highlight(
            self.blank.shape,
            self.rows[-1],
            self.angles[-1],
            np.array([83, 83]),
            self.sizes,
            14,
        )
        self.assertGreater(
            gain(old.shape, self.rows[-1], np.array([83, 83]), self.sizes, 14), 0
        )
        self.assertFalse(self.check(old, self.blank, self.blank)["overlap"][0].any())
        old[0, 0] = True
        self.assertIs(self.check(old, self.blank, self.blank)["overlap"][0], old)

    def test_healthy_overlap_limit_is_strict(self):
        old = highlight(
            self.blank.shape,
            self.rows[-1],
            self.angles[-1],
            np.array([83, 83]),
            self.sizes,
            14,
        )
        self.lengths[:2] = 76
        self.assertIs(self.check(old, self.blank, self.blank)["overlap"][0], old)

    def test_same_size_classification_keeps_warning(self):
        old = highlight(
            self.blank.shape,
            self.rows[-1],
            self.angles[-1],
            np.array([83, 83]),
            self.sizes,
            14,
        )
        self.rows[-1, 1, 2] = -1
        self.assertIs(self.check(old, self.blank, self.blank)["recheck"][0], old)

    def test_only_retire_unconfirmed_color_only_mask(self):
        for coarse, updated in [(self.blank, self.blank), (self.tile, self.tile)]:
            self.assertIs(
                self.check(self.tile, coarse, updated)["recheck"][0], self.tile
            )
        self.assertFalse(self.check(self.tile, self.tile, self.blank)["color"][0].any())

    def test_recheck_short_part_after_clearing_color(self):
        self.lengths[-1] = [76, 34]
        out = self.check(self.tile, self.tile, self.blank)
        self.assertFalse(out["joint"][0].any())
        self.assertTrue(out["recheck"][0].any())
        self.assertFalse((out["recheck"][0] & self.tile).any())
        self.assertEqual(self.tile.sum(), 256)
