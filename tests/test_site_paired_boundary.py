import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_inventory import Inventory
from normal_parts.site_paired_boundary import fit_boundary, outline, radii


class PairedBoundaryTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((90, 120), bool)
        self.mask[10:80, 10:110] = True
        self.points = np.array([[40, 45], [78, 45]])

    def test_require_touching_comparable_parts(self):
        mask = outline(self.mask, self.points, [22, 22])
        self.assertTrue(mask[45, 59])
        self.assertFalse(mask[12, 12])
        for sizes in ([15, 15], [40, 40], [18, 30]):
            self.assertIs(outline(self.mask, self.points, sizes), self.mask)

    def test_require_support_from_previous_warning(self):
        mask = np.roll(self.mask, 45, axis=0)
        self.assertIs(outline(mask, self.points, [22, 22]), mask)

    def test_only_unchanged_edge_predictions(self):
        detector = Inventory(Mock(), edges=Mock(), paired_boundary=Mock())
        image = np.zeros((*self.mask.shape, 3), "B")
        empty = np.zeros_like(self.mask)
        detector.edges.predict.return_value = self.mask
        detector.paired_boundary.predict.return_value = empty
        with patch.object(detector, "_inventory", return_value=empty) as initial:
            self.assertIs(detector.predict(image), empty)
            initial.return_value = self.mask
            self.assertIs(detector.predict(image), self.mask)
            initial.return_value = empty
            detector.color_choice = Mock()
            revised = np.roll(self.mask, 1, axis=0)
            detector.color_choice.predict.return_value = revised
            self.assertIs(detector.predict(image), revised)
            detector.paired_boundary.predict.assert_called_once()

    def test_learn_outer_drop_and_preserve_rng(self):
        rows = np.zeros((4, 128, 44), "f")
        self.assertIsNone(fit_boundary(rows, 42, steps=2))
        rows[:, :, 12:23] = 150
        state = torch.random.get_rng_state()
        net, edge = fit_boundary(rows, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(edge, 23)
        self.assertEqual(radii(net, rows, 18).shape, (4,))
