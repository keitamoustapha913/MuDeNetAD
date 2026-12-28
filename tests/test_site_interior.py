import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_exposure import Support
from normal_parts.site_interior import Interior, centers, measure


class InteriorTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((144, 144, 3), 230, "uint8")
        cv.circle(self.image, (72, 72), 50, (40, 100, 200), -1)
        self.support = Support(np.ones((144, 144), bool), 48, 110)

    def test_fill_only_changes_center_search(self):
        cv.circle(self.image, (72, 72), 7, (235, 235, 235), -1)
        self.assertEqual(centers(self.image, self.support, False), [])
        self.assertEqual(centers(self.image, self.support), [(72, 72)])
        self.assertTrue((self.image[72, 72] == 235).all())

    def test_no_location_without_support(self):
        self.support.region[:] = False
        self.assertEqual(centers(self.image, self.support), [])
        self.assertIsNone(Interior.learn(None, [], [], 42))

    def test_single_minimum_has_zero_secondary_contrast(self):
        crop = self.image[24:120, 24:120].copy()
        cv.circle(crop, (44, 43), 4, (12, 18, 24), -1)
        _, second, peaks = measure(crop)
        self.assertEqual(len(peaks), 1)
        self.assertEqual(second, 0)

    def test_pair_is_outlined_and_prior_is_protected(self):
        intact = []
        for i in range(8):
            im = self.image.copy()
            cv.circle(im, (60, 70), 4, (10 + i, 20, 30), -1)
            intact.append(im)
        before = torch.get_rng_state()
        model = Interior.learn(self.support, intact[:6], intact[6:], 7)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(np.isfinite(model.validation_rmse).all())
        empty = np.zeros(self.image.shape[:2], bool)
        self.assertFalse(any(m.any() for m in model.options(intact[0], empty)))
        damaged = intact[0].copy()
        cv.circle(damaged, (84, 70), 4, (10, 20, 30), -1)
        for mask in model.options(damaged, empty):
            self.assertTrue(mask[70, 60] and mask[70, 84])
            self.assertFalse(mask[70, 72])
        prior = ~empty
        for mask in model.options(damaged, prior):
            self.assertIs(mask, prior)
