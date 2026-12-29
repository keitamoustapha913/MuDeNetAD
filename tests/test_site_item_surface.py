import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_item_surface as items


class ItemSurfaceTest(unittest.TestCase):
    def test_absent_assortment_needs_no_data(self):
        rows = [(False, True, 10, 12, 8)]
        out = items.extend(None, {7: {"boundary_support": rows}}, {})
        for key in items.METHODS:
            self.assertEqual(out[7][key], rows)

    def test_local_peak_ignores_stronger_distant_edge(self):
        field = np.zeros((80, 80), "f")
        field[:20] = 4
        field[50:70, 50:70] = 2
        whole, local = items.responses(field, [[60, 60]], 16)
        self.assertEqual(whole.max(), 4)
        self.assertEqual(local.max(), 2)
        self.assertTrue(np.isneginf(local[0, 0]))

    def test_only_empty_predictions_and_only_after_calibration(self):
        field = np.ones((32, 32), "f")
        normal = (field, (field, field))
        strong = (field, (field * 2, field * 2))
        rows = [
            (False, False, 0, field.size, 0),
            (False, True, 3, 5, 2),
            (True, False, 0, 0, 0),
        ]
        truth = np.ones_like(field, bool)
        with patch.object(items, "measure", side_effect=[normal, strong, normal]):
            out = items.review(None, None, [None], [None] * 3, rows, lambda i: truth)
        self.assertEqual(out["boundary_support"], rows)
        for key in items.METHODS[1:]:
            self.assertEqual(out[key][0][2:], (field.size,) * 3)
            self.assertEqual(out[key][1:], rows[1:])
