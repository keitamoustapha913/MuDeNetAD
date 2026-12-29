import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_socket_fill import Contact, complete, region, split


class SocketFillTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.zeros((50, 60, 3), np.uint8)
        self.matrix = np.eye(2, 3, dtype="f")
        self.row = [(0, self.tile, self.matrix)] * 2
        self.bridge = Mock(axis=0, pitch=20, width=6, pairs=[np.zeros((2, 2))])
        self.bridge.orient.side_effect = lambda x: x

    def test_cells_are_centered_and_require_matching_types(self):
        cells, start = split(self.row, self.bridge)
        self.assertEqual(cells.shape, (2, 2, 20, 60, 3))
        self.assertEqual(start, 5)
        self.assertIsNone(split(self.row[:1], self.bridge))
        self.assertIsNone(
            split([self.row[0], (1, self.tile, self.matrix)], self.bridge)
        )

    def test_region_follows_training_difference(self):
        full = np.zeros((5, 25, 50, 3), np.float32)
        empty = full.copy()
        self.assertIsNone(region(full, empty))
        full[:, 8:18, 30:45] = 100
        x, y, w, h = region(full, empty)
        self.assertTrue(x <= 37 < x + w and y <= 13 < y + h)
        self.assertLess(w, 25)

    def test_confident_opposite_slot_supplies_expected_position(self):
        reg, net = Mock(), Mock()
        reg.aligned.return_value = self.row
        model = Contact(reg, (30, 5, 10, 10), net)
        mask = np.zeros(self.tile.shape[:2], bool)
        mask[35, 3] = True
        net.return_value = torch.tensor([-5, -6, -8, 7])
        result = model.predict(self.bridge, self.tile, mask)
        self.assertTrue(result[35, 35] and result[35, 3])
        self.assertFalse(result[15, 35])
        net.return_value = torch.tensor([-3, -6, -8, 7])
        self.assertIs(model.predict(self.bridge, self.tile, mask), mask)
        net.return_value = torch.tensor([-5, -6, -8, 2])
        self.assertIs(model.predict(self.bridge, self.tile, mask), mask)

    def test_cross_cell_warning_is_realigned(self):
        mask = np.zeros((50, 60), bool)
        mask[2:35, 5] = True
        result = complete(mask, self.matrix, mask.shape, (35, 35), 20, 6)
        self.assertFalse(result[2, 5])
        self.assertTrue(result[35, 5] and result[35, 35])

    def test_empty_and_large_masks_bypass_registration(self):
        model = Contact(Mock(), (), Mock())
        for value in (True, False):
            mask = np.full((50, 60), value)
            self.assertIs(model.predict(self.bridge, self.tile, mask), mask)
        model.registration.aligned.assert_not_called()
