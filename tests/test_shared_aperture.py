import unittest

import cv2 as cv
import numpy as np

from normal_parts.shared_aperture import (
    Aperture,
    Opening,
    features,
    labels,
    opening,
    outline,
)


class ApertureTest(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((180, 180), bool)
        self.image = np.full((180, 180, 3), 45, "B")
        cv.circle(self.image, (90, 90), 32, (185, 185, 185), -1)
        cv.circle(self.image, (90, 90), 15, (30, 30, 30), -1)

    def test_find_hole_inside_region(self):
        hole = opening(self.image, self.region)
        self.assertEqual(hole.center, (90, 90))
        self.assertAlmostEqual(hole.radius, 15, delta=2)
        self.region[:, 90:] = False
        self.assertIsNone(opening(self.image, self.region))

    def test_boundary_labels_do_not_include_center(self):
        hole = Opening(15, (90, 90))
        known = self.image[:, :, 0] > 150
        x, y = labels(self.image, hole, known)
        self.assertEqual(x.shape, (len(y), 14))
        self.assertTrue(y.any())
        self.assertFalse(y.all())
        self.assertTrue(np.isfinite(x).all())

    def test_angular_variation_and_empty_center(self):
        hole = Opening(15, (90, 90))
        scores = np.zeros((90, 256), "f")
        scores[30] = 0.8
        scores[36, :50] = 1
        scores[30, :50] = 0
        scores[10] = 1
        uniform = outline(hole, scores, self.region.shape, False)
        adaptive = outline(hole, scores, self.region.shape)
        for mask in (uniform, adaptive):
            self.assertFalse(mask[90, 90])
            self.assertTrue(mask[90, 110])
            self.assertFalse(mask[90, 140])
        self.assertGreater(adaptive.sum(), uniform.sum())

    def test_preserve_existing_masks_and_ordinary_holes(self):
        detector = Aperture(None, self.region, 18, 0)
        prior = np.zeros_like(self.region)
        self.assertIs(detector.options(self.image, prior)["complete"], prior)
        prior[0, 0] = True
        detector.limit = 0
        self.assertIs(detector.options(self.image, prior)["complete"], prior)

    def test_sampling_constant_intensity(self):
        f, coords = features(np.zeros_like(self.image), (90, 90), 40)
        self.assertEqual(coords.shape, (40, 256, 2))
        self.assertTrue(np.isfinite(f).all())
        self.assertFalse(f[:, :, :7].any())

    def test_requires_existing_size_model(self):
        self.assertIsNone(Aperture.learn(None, [self.image], [self.image], 42))
