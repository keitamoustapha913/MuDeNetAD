import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.site_faint_opening import FaintOpening, coverage, scan


class FaintOpeningTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((160, 160, 3), 90, np.uint8)
        cv.circle(self.image, (80, 80), 22, (55, 55, 55), -1)
        self.model = SimpleNamespace(boundary=np.ones((160, 160), bool))
        self.review = FaintOpening((15, 22), 1.0, 0.95, None)

    def test_find_dim_opening_and_mask_assigned_center(self):
        strength, point, _ = scan(self.image, self.model, (15, 22), [])
        self.assertLess(np.linalg.norm(np.array(point) - 80), 2)
        masked = scan(self.image, self.model, (15, 22), [np.array([80, 80])])
        self.assertLess(masked[0], strength)

    def test_coverage_counts_directions_independently(self):
        profiles = np.zeros((2, 128, 30), "f")
        profiles[0, :64, 15:] = 25
        profiles[1, :, 15:] = 10
        np.testing.assert_array_equal(coverage(profiles, 15), [0.5, 0.0])

    @patch.object(FaintOpening, "locate")
    def test_weak_incomplete_and_overlapping_proposals_preserve_prior(self, locate):
        prior = np.zeros((160, 160), bool)
        prior[0, 0] = True
        locate.return_value = (1.0, (80, 80), 22)
        self.assertIs(self.review.predict(self.model, self.image, prior), prior)
        locate.return_value = (3.0, (80, 80), 22)
        self.assertIs(
            self.review.predict(self.model, np.zeros_like(self.image), prior), prior
        )
        result = self.review.predict(self.model, self.image, prior)
        self.assertTrue(result[80, 115])
        self.assertFalse(result[0, 0])
        prior[80, 115] = True
        self.assertIs(self.review.predict(self.model, self.image, prior), prior)
