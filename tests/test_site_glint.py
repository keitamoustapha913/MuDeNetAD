import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_glint import Glint, ridges


class GlintTests(unittest.TestCase):
    def setUp(self):
        self.region = np.ones((96, 128), bool)
        self.blank = np.full((96, 128, 3), 100, "B")
        self.image = self.blank.copy()
        cv.line(self.image, (12, 44), (114, 44), (200, 200, 200), 3)

    def test_require_two_flanks_and_selected_region(self):
        self.assertTrue(ridges(self.image, self.region))
        step = self.blank.copy()
        step[44:] = 200
        self.assertFalse(ridges(step, self.region))
        self.assertFalse(ridges(self.image, ~self.region))
        self.assertFalse(ridges(self.blank, self.region))

    def test_no_evidence(self):
        split = SimpleNamespace(region=self.region, scale=20)
        self.assertIsNone(Glint.learn(None, [self.image], [self.image], 42))
        self.assertIsNone(Glint.learn(split, [self.blank], [self.image], 42))

    def test_normal_calibration_and_existing_predictions(self):
        split = SimpleNamespace(region=self.region, scale=20)
        dull = self.image.copy()
        dull[dull > 100] = 120
        state = torch.get_rng_state()
        model = Glint.learn(split, [dull], [dull], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        empty = ~self.region
        for mask in model.options(dull, empty):
            self.assertFalse(mask.any())
        for mask in model.options(self.image, empty):
            self.assertTrue(mask[44, 64])
            self.assertFalse(mask[0].any())
        prior = empty.copy()
        prior[0, 0] = True
        for mask in model.options(self.image, prior):
            np.testing.assert_array_equal(mask, prior)

    def test_stronger_healthy_training_ridge_sets_lower_bound_on_limit(self):
        split = SimpleNamespace(region=self.region, scale=20)
        dull = self.image.copy()
        dull[dull > 100] = 120
        model = Glint.learn(split, [self.image], [dull], 42)
        for mask in model.options(self.image, ~self.region):
            self.assertFalse(mask.any())
