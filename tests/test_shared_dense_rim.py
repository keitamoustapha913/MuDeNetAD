import unittest

import cv2 as cv
import numpy as np
from torch import nn

from normal_parts.shared_aperture import Opening
from normal_parts.shared_dense_rim import compare, examples, options, threshold


class RimTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((160, 160, 3), "B")
        self.hole = Opening(15, (80, 80))
        cv.circle(self.image, self.hole.center, 29, (180, 180, 180), -1)
        cv.circle(self.image, self.hole.center, 15, (0, 0, 0), -1)

    def test_limit_has_one_pixel_margin(self):
        self.assertEqual(threshold([None, self.hole, Opening(17, (40, 40))]), 18)
        self.assertEqual(threshold([None]), np.inf)

    def test_healthy_edges_produce_positive_and_negative_samples(self):
        x, y = examples(self.image, self.hole)
        self.assertTrue(y.any())
        self.assertFalse(y.all())
        self.assertGreater((x[y, 9] - x[y, 11]).mean(), (x[~y, 9] - x[~y, 11]).mean())

    def test_joint_preserves_open_center(self):
        net = nn.Linear(14, 1)
        nn.init.zeros_(net.weight)
        m = dict(options(self.image, self.hole, net))["joint"]
        self.assertFalse(m[80, 80])
        self.assertTrue(m[80, 103])
        self.assertFalse(m[80, 115])

    def test_no_training_openings_retains_masks(self):
        prior = self.image[:, :, 0] > 0
        region = np.zeros_like(prior)
        out, limit, changed = compare(
            [self.image], [self.image], region, [self.image], [prior], 42
        )
        self.assertEqual(changed, [])
        self.assertEqual(limit, np.inf)
        for masks in out.values():
            np.testing.assert_array_equal(masks[0], prior)
