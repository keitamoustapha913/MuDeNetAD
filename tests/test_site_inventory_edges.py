import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_inventory_edges import InventoryEdges, explained, interior


class InventoryEdgesTest(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((100, 120), bool)
        self.region[10:90, 10:110] = True
        self.compact = SimpleNamespace(
            population=SimpleNamespace(count=2, cutoff=0.0, radius=2),
            boundary=self.region,
            pattern=np.zeros((20, 20)),
        )
        self.image = np.zeros((*self.region.shape, 3), np.uint8)

    def test_margin_relative_to_part_size(self):
        inside = interior(self.compact, 4)
        self.assertEqual(inside.sum(), 64 * 84)
        self.assertFalse(inside[16, 30])
        self.assertTrue(inside[18, 30])

    @patch("normal_parts.site_inventory_edges.peak")
    @patch("normal_parts.site_inventory_edges.candidates")
    def test_recover_unaccounted_normal_part(self, detect, peak):
        rows = np.array([[[1.0, 30.0, 30.0], [-1.0, 50.0, 50.0]]])
        detect.return_value = (rows, None)
        peak.return_value = (4.0, np.array([75, 65]))
        mask = explained(self.image, self.compact, (6, 9), 2.0)
        self.assertTrue(mask[30, 30] and mask[65, 75])
        self.assertFalse(mask[50, 50])
        self.assertFalse(explained(self.image, self.compact, (6, 9), 4.0)[65, 75])
        rows[0, 1, 0] = 1.0
        peak.reset_mock()
        self.assertTrue(explained(self.image, self.compact, (6, 9), 2.0)[50, 50])
        peak.assert_not_called()

    @patch.object(InventoryEdges, "measure")
    def test_preserve_nonempty_masks_and_normal_maximum(self, measure):
        detector = InventoryEdges(None, self.region, None, 0.0, 20)
        prior = self.region.copy()
        self.assertIs(detector.predict(None, self.image, prior), prior)
        measure.assert_not_called()
        prior[:] = False
        measure.return_value = (20, self.region)
        self.assertIs(detector.predict(None, self.image, prior), prior)
        measure.return_value = (21, self.region)
        np.testing.assert_array_equal(
            detector.predict(None, self.image, prior), self.region
        )
