import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_aperture import Aperture, calibration, fit, inner_disk
from normal_parts.site_arc_gap import polar
from normal_parts.site_inventory import Inventory


class ApertureTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((92, 92, 3), "B")
        cv.circle(self.image, (46, 46), 21, (200,) * 3, -1)
        cv.circle(self.image, (46, 46), 12, (0,) * 3, -1)
        y, x = np.ogrid[:92, :92]
        self.mask = np.hypot(x - 46, y - 46) < 23

    def test_correct_small_offset_and_keep_material(self):
        center = np.array([45, 47])
        row = polar(self.image, center[None], 55)[0]
        disk = inner_disk(self.mask.shape, center, row)
        self.assertTrue(disk[46, 46])
        self.assertFalse(disk[46, 60])
        np.testing.assert_allclose(np.argwhere(disk).mean(0), [46, 46], atol=0.5)

    def test_require_confidence_and_enclosure(self):
        detector = Aperture(None, 55, 1)
        with patch("normal_parts.site_aperture.confidence", return_value=[2]):
            result = detector.predict(self.image, self.mask)
            self.assertFalse(result[46, 46])
            self.assertTrue(result[46, 62])
            self.assertFalse((result & ~self.mask).any())
            cut = self.mask.copy()
            cut[:, 46] = False
            self.assertIs(detector.predict(self.image, cut), cut)
            detector.limit = 3
            self.assertIs(detector.predict(self.image, self.mask), self.mask)

    def test_only_review_unchanged_edge_warning(self):
        detector = Inventory(Mock(), edges=Mock(), aperture=Mock())
        blank = np.zeros_like(self.mask)
        detector.edges.predict.return_value = self.mask
        detector.aperture.predict.return_value = blank
        with patch.object(detector, "_inventory", return_value=blank) as base:
            self.assertIs(detector.predict(self.image), blank)
            base.return_value = self.mask
            self.assertIs(detector.predict(self.image), self.mask)
            base.return_value = blank
            detector.patch_memory = Mock()
            revised = np.roll(self.mask, 1, axis=0)
            detector.patch_memory.predict.return_value = revised
            self.assertIs(detector.predict(self.image), revised)
            detector.aperture.predict.assert_called_once()

    def test_repeatable_training_and_calibration(self):
        data = polar(self.image, np.array([[46, 46]]), 55)[None]
        state = torch.random.get_rng_state()
        a = fit(data, 12, 7, steps=2)
        b = fit(data, 12, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))
        profiles = np.median(data[0], axis=1)
        np.testing.assert_array_equal(calibration(profiles), calibration(profiles))
