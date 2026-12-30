import unittest

import numpy as np

from normal_parts import site_cell_footprint as footprint


class TestCellFootprint(unittest.TestCase):
    def setUp(self):
        _y, x = np.indices((12, 24))
        self.cells = np.stack([x < 12, x >= 12])
        self.fields = np.zeros((4, 12, 24), "f")
        self.fields[:, [3, 3, 8, 8], [3, 8, 3, 8]] = 1
        self.fields[:, :, 12:] = self.fields[:, :, :12]

    def test_fill_holes_within_each_cell(self):
        seen, hull, expanded = footprint.outlines(self.fields, self.cells)
        self.assertFalse(seen[5, 5])
        self.assertTrue(hull[5, 5])
        self.assertFalse(hull[5, 9])
        self.assertTrue(expanded[5, 9])
        self.assertFalse(expanded[5, 12])

    def test_skip_inconsistent_mass(self):
        self.fields[:, :, 12:] *= 0.5
        self.assertIsNone(footprint.outlines(self.fields, self.cells))

    def test_partial_warning_and_unflagged_cells_untouched(self):
        warnings = self.cells.copy()
        warnings[1, 0] = False
        masks = footprint.refine(self.fields, self.cells, warnings)
        self.assertFalse(masks[1].any())
        self.assertFalse(masks[0, :, :, 12:].any())
        self.assertEqual(masks[0, 1].sum(), 36)
