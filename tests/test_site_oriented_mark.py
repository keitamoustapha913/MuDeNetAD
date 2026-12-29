import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts.site_oriented_mark import OrientedMark, aligned, candidates


class OrientedMarkTests(unittest.TestCase):
    def test_find_and_align_vertical_mark(self):
        image = np.full((160, 240, 3), 170, np.uint8)
        image[50:110, 116:124] = 15
        core = np.zeros((80, 120), "B")
        core[36:44, 55:65] = 1
        score, xy, angle = candidates(image, [core])[0]
        self.assertGreater(score, 130)
        self.assertLessEqual(abs(angle - 90), 5)
        crop, mat = aligned(image, xy, angle)
        self.assertLess(crop[16, 48, 0], 50)
        self.assertGreater(crop[3, 48, 0], 150)
        np.testing.assert_allclose(
            mat @ np.r_[np.array(xy) * 2 + 0.5, 1], [48, 16], atol=1e-5
        )

    @patch("normal_parts.site_oriented_mark.response")
    @patch("normal_parts.site_oriented_mark.candidates")
    def test_margin_and_inverse_mapping(self, find, network):
        image = np.zeros((160, 240, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        model = OrientedMark([None], [5], [8], None)
        network.return_value = np.ones((32, 96), "f")
        find.return_value = [(10, (60, 40), 90)]
        self.assertFalse(model.predict(image, prior).any())
        find.return_value = [(11, (60, 40), 90)]
        result = model.predict(image, prior)
        _, _, w, h = cv.boundingRect(result.astype("B"))
        self.assertTrue(result[80, 120])
        self.assertGreater(h, w)
        self.assertIs(model.predict(image, result), result)

    def test_abstain_without_training_or_eligible_region(self):
        self.assertIsNone(OrientedMark.learn([], [], [], 42))
        self.assertIsNone(
            OrientedMark.learn([], np.zeros((1, 160, 240, 3), "B"), [], 42)
        )
