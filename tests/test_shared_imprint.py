import unittest

import cv2 as cv
import numpy as np

from normal_parts.shared_imprint import Imprint, Print, align, crop, outline


class TestImprint(unittest.TestCase):
    def setUp(self):
        self.t = np.random.default_rng(42).integers(
            50, 200, (48, 56, 3), dtype=np.uint8
        )
        self.image = np.zeros((140, 160, 3), dtype=np.uint8)
        self.image[45:93, 51:107] = self.t
        self.box = np.array([12, 10, 14, 12])

    def test_alignment(self):
        patch, matrix, score = align(self.image, self.t, False)
        np.testing.assert_array_equal(patch, self.t)
        np.testing.assert_array_equal(matrix[:, 2], [51, 45])
        self.assertGreater(score, 0.99)

    def test_tilt(self):
        transform = cv.getRotationMatrix2D((79, 69), 3, 1)
        turned = cv.warpAffine(self.image, transform, (160, 140))

        def difference(refine):
            patch, _, _ = align(turned, self.t, refine)
            return np.abs(patch.astype("f") - self.t).mean()

        self.assertLess(difference(True), difference(False))

    def test_mask_maps_back(self):
        shift = (1, -2)
        view, _ = crop(self.image, shift, self.box)
        model = Print.learn(self.box, [view] * 4, np.zeros(4, int), 3)
        altered = self.image.copy()
        altered[61:70, 74:85] = 255
        mask = model.predict(altered, shift, 0, True)
        self.assertTrue(mask[65, 80])
        self.assertFalse(mask[0, 0])
        self.assertFalse(model.predict(self.image, shift, 0, True).any())

    def test_reject_broad_and_border_only(self):
        z = np.full((50, 50), 9.0)
        self.assertFalse(outline(z, 3).any())
        z[3:] = 0
        self.assertFalse(outline(z, 3).any())
        self.assertIsNone(Imprint.learn(None, [], []))

    def test_require_new_overlap(self):
        from unittest.mock import Mock

        ref = Mock()
        ref.box = self.box
        model = Imprint(Mock(), [ref])
        model.model.scores.return_value = (0, 0, 0, 0, 0)
        prior = np.zeros(self.image.shape[:2], bool)
        prior[1, 1] = True
        a, b = prior.copy(), prior.copy()
        a[3, 3] = True
        b[4, 4] = True
        ref.predict.side_effect = [a, b]
        np.testing.assert_array_equal(
            model.options(self.image, prior)["complete"], prior
        )
        b[3, 3] = True
        ref.predict.side_effect = [a, b]
        np.testing.assert_array_equal(model.options(self.image, prior)["complete"], b)
        self.assertEqual(prior.sum(), 1)
