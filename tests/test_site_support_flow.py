import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_support_flow as flow


class SupportFlowTests(unittest.TestCase):
    def test_features_use_cell_centers(self):
        tile = np.full((24, 32, 3), 120, "B")
        field = flow.features(tile)
        self.assertEqual(field.shape, (6, 8, 18))
        np.testing.assert_array_equal(field[..., 0], 120)
        np.testing.assert_array_equal(field[..., 1:], 0)

    def test_exclude_border_peak_and_project_selected_component(self):
        matrix = np.array([[-1, 0, 50], [0, 1, 3]], "f")
        field = np.zeros((10, 10), "f")
        field[0, 0] = 100
        field[5, 3] = 5
        with patch.object(flow, "responses", return_value=[(matrix, (field, field))]):
            best = flow.strongest([], None, 2)[0]
        self.assertEqual(best[:2], (5, (5, 3)))
        self.assertIsNone(flow.project(best, 5, (50, 60)))
        mask = flow.project(best, 4, (50, 60))
        self.assertTrue(mask[25, 36])
        self.assertFalse(mask[5, 48])

    def test_small_or_missing_tiles(self):
        tile = np.zeros((6, 7, 18), "f")
        self.assertIsNone(flow.fit([[(1, tile, None)]], 3, 42))
        self.assertIsNone(flow.project(None, 0, (10, 10)))
