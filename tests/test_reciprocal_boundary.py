import unittest

import numpy as np

from normal_parts import reciprocal_boundary as boundary
from normal_parts.reciprocal_context_check import localization


class BoundaryTest(unittest.TestCase):
    def test_edge_offset_is_measured_on_the_image(self):
        image = np.zeros((80, 80, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        mask[24:56, 24:56] = True
        for distance in (2, 6):
            image.fill(0)
            image[24 - distance : 56 + distance, 24 - distance : 56 + distance] = 255
            curve = boundary.profile(image, mask, 9)
            peak = boundary.offset([curve])
            self.assertIn(peak, (distance, distance + 1))

    def test_ambiguous_or_empty_masks_abstain(self):
        image = np.zeros((40, 30, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        for missing in (mask, ~mask, None):
            self.assertIsNone(boundary.profile(image, missing, 5))
        self.assertEqual(boundary.offset([]), 0)
        self.assertEqual(boundary.offset([[1, 2, 3]]), 0)
        self.assertEqual(boundary.offset([[1, 1, 1]]), 0)

    def test_expansion_preserves_ids_and_input(self):
        mask = np.zeros((10, 15), bool)
        mask[0, 0] = True
        expanded = boundary.expand({7: mask}, 3)
        self.assertEqual(list(expanded), [7])
        self.assertEqual(expanded[7].sum(), 16)
        self.assertEqual(mask.sum(), 1)

    def test_combined_dice_counts_healthy_predictions_once(self):
        groups = np.array(["good", "logical_anomalies", "structural_anomalies"])
        truth = np.array([[[0, 0]], [[1, 1]], [[1, 0]]], bool)
        maps = np.array([[[1, 0]], [[1, 1]], [[0, 0]]], "f")
        self.assertEqual(
            localization(maps, groups, truth, "combined"), (1, 0.66667, 0.5)
        )
        self.assertEqual(localization(maps, groups, truth), (1, 0.8, 1.0))
        self.assertEqual(
            localization(maps, groups, truth, "structural_anomalies"), (0, 0.0, 0.0)
        )
