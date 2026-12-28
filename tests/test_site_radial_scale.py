import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_radial_scale import RadialScale, scan_scales, segment


class RadialScaleTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((180, 190, 3), np.uint8)
        self.center = np.array([95, 90])
        cv.circle(self.image, tuple(self.center), 44, (180, 180, 180), -1)
        cv.circle(self.image, tuple(self.center), 30, (0, 0, 0), -1)
        self.model = SimpleNamespace(boundary=np.ones(self.image.shape[:2], bool))
        self.radii = (15, 22)

    def test_scale_and_location_from_evidence(self):
        rows = scan_scales(self.image, self.model, self.radii)
        value, scale, x, y = rows[rows[:, 0].argmax()]
        self.assertGreater(value, 0)
        self.assertAlmostEqual(scale, 2, delta=0.13)
        self.assertLess(np.linalg.norm(self.center - [x, y]), 2)
        self.model.boundary[:] = False
        self.assertEqual(scan_scales(self.image, self.model, self.radii)[:, 0].max(), 0)

    def test_both_projections_keep_center_empty(self):
        for net in (None, torch.nn.Identity()):
            mask = segment(self.image, self.center, net, self.radii)
            self.assertTrue(mask[90, 130])
            self.assertFalse(mask[90, 95] or mask[90, 145])
            self.assertEqual(mask.dtype, bool)

    @patch("normal_parts.site_radial_scale.scan_scales")
    def test_below_calibration_and_empty_replacement_preserve_prior(self, scan):
        review = RadialScale(self.radii, 5.0, None)
        prior = self.model.boundary.copy()
        scan.return_value = np.array([[5.0, 2.0, 95.0, 90.0]])
        self.assertIs(review.predict(self.model, self.image, prior), prior)
        scan.return_value[0, 0] = 6.0
        self.assertIs(
            review.predict(self.model, np.zeros_like(self.image), prior), prior
        )
        self.assertFalse(review.predict(self.model, self.image, prior)[90, 95])
