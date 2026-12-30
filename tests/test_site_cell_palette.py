import unittest

import numpy as np

from normal_parts import site_cell_palette as palette


class TestCellPalette(unittest.TestCase):
    def test_require_stability_and_two_directions(self):
        y, x = np.indices((8, 8))
        cells = np.stack([((x // 4) + 2 * (y // 4)) == i for i in range(4)])
        area = np.full((7, 4), 5.0)
        area[-1] = 0
        self.assertEqual(len(palette.layout(cells, area, 4, 6)), 4)
        self.assertIsNone(palette.layout(cells, area, 4, 7))
        self.assertIsNone(palette.layout(cells[:2], area[:, :2], 4, 6))

    def test_distance_to_repeated_color(self):
        im = np.zeros((4, 4, 3), np.uint8)
        im[0, 0, 1] = 12
        table = palette.palette([im])
        scores = table[palette.codes(im)]
        self.assertEqual(scores[0, 0], 3)
        self.assertEqual(scores.sum(), 3)

    def test_weak_peak_does_not_select_background(self):
        x = np.zeros((6, 6), "f")
        x[0, 0] = 1
        x[3, 3] = 20
        x[3, 4] = 4
        mask = palette.components(x, 0.5, 0.15)
        self.assertEqual(mask.sum(), 2)
        self.assertTrue(mask[3, 4])
        self.assertFalse(palette.components(x, 20, 0.15).any())

    def test_ignore_unrelated_surplus_when_reviewing_shortage(self):
        field = np.zeros((8, 16), "f")
        field[:4, 8:] = 1
        warning = field > 0
        warning[:, :8] = True
        boxes = [np.s_[:, :8], np.s_[:, 8:]]
        self.assertFalse(palette.residual_cells(field, warning, boxes, 20).any())
        field[0, :6] = 1
        residual = palette.residual_cells(field, warning, boxes, 20)
        self.assertTrue(residual[:, :8].all())
        self.assertFalse(residual[:, 8:].any())

    def test_partial_prefers_nearby_evidence(self):
        x = np.zeros((8, 8), "f")
        x[3, 3] = 1
        color = np.zeros((16, 16), bool)
        color[14, 14] = True
        found = palette.partial(x, x > 0, color, 4)
        self.assertTrue(found[6, 6])
        self.assertFalse(found[14, 14])
        color[6, 6] = True
        np.testing.assert_array_equal(palette.partial(x, x > 0, color, 4), color)

    def test_blank_removes_alarm_and_none_preserves_it(self):
        base = np.array([[10, 3, 1]])
        truth = np.zeros((1, 5, 5), bool)
        truth[0, 0, :3] = True
        blank = np.zeros_like(truth[0])
        updates = [(None, blank, truth[0], None, None)]
        result = palette.combine(base, updates, truth)
        np.testing.assert_array_equal(
            result[0, :4], [[10, 3, 1], [10, 3, 1], [0, 3, 0], [3, 3, 3]]
        )
