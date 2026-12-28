import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_exposure import Support
from normal_parts.site_furrow import Furrow, context, outline, strongest


class FurrowTest(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((96, 96, 3), 170, "uint8")

    def test_constant_surface_has_no_outline(self):
        line = strongest(self.crop)
        self.assertEqual(line[0], 0)
        self.assertFalse(outline(self.crop, line).any())

    def test_single_edge_is_not_a_trough(self):
        self.crop[:48] = 20
        self.assertLess(strongest(self.crop)[0], 1)

    def test_rotation_and_projection(self):
        cv.line(self.crop, (30, 43), (60, 43), (20, 20, 20), 2)
        for k in range(4):
            image = np.rot90(self.crop, k).copy()
            line = strongest(image)
            self.assertGreater(line[0], 80)
            self.assertEqual(len(context(image, line)), 14)
            restored = np.rot90(outline(image, line), -k)
            self.assertTrue(restored[43, 44])
            self.assertFalse(restored[:20].any())

    def test_fit_and_prior(self):
        support = Support(np.ones((144, 144), bool), 48, 100)
        images = []
        for i in range(8):
            im = np.full((144, 144, 3), 250, "uint8")
            cv.circle(im, (72, 72), 54, (50, 100, 170 + i), -1)
            images.append(im)
        before = torch.get_rng_state()
        model = Furrow.learn(support, images[:6], images[6:], 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(np.isfinite(model.validation_rmse).all())
        prior = np.zeros((144, 144), bool)
        cv.line(im, (60, 72), (84, 72), (10, 10, 10), 2)
        for mask in model.options(im, prior):
            self.assertTrue(mask[72, 72])
        prior[3, 3] = True
        self.assertTrue(all(m is prior for m in model.options(im, prior)))

    def test_no_eligible_centers(self):
        self.assertIsNone(Furrow.learn(None, [], [], 42))
        empty = Support(np.zeros((96, 96), bool), 20, 100)
        self.assertIsNone(Furrow.learn(empty, [self.crop], [self.crop], 42))
