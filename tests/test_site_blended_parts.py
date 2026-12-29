import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_blended_parts as blend


class BlendedPartsTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((192, 256, 3), 60, "B")
        cv.circle(self.image, (50, 80), 12, (200,) * 3, -1)
        self.region = np.zeros(self.image.shape[:2], bool)
        self.region[36:-36, 36:-36] = True

    def samples(self):
        pairs = np.array([[[[40, 50], [100, 50]], [[40, 130], [125, 130]]]])
        points = np.array([[[50, 80, 1], [170, 100, 0]]])
        patterns = np.zeros((2, 49, 106), bool)
        patterns[:, 18:30, :58] = True
        patterns[1, 18:30, 58:86] = True
        return blend.synthesize(
            [self.image], pairs, points, [60 + patterns * 100], patterns, self.region, 7
        )

    def test_blending_keeps_clean_negative_and_ignores_excluded_pixels(self):
        original = self.region.copy()
        inputs, targets = self.samples()
        self.assertEqual(inputs.shape, (6, 4, 24, 24))
        self.assertGreater(targets[:-1].max(), 0)
        self.assertEqual(targets[-1].max(), 0)
        self.assertEqual(targets.min(), -1)
        np.testing.assert_array_equal(self.region, original)
        np.testing.assert_array_equal(inputs, self.samples()[0])
        self.region.fill(False)
        self.assertIsNone(self.samples())

    def test_repeatable_fit_and_original_output_size(self):
        data = self.samples()
        state = torch.random.get_rng_state()

        def infer():
            return blend.predict(blend.fit(data, 7, steps=3), self.image)

        scores = infer()
        self.assertEqual(scores.shape, self.region.shape)
        np.testing.assert_allclose(scores, infer())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_texture_must_be_unexplained_and_inside(self):
        self.image[70:100, 100:160:2] = 220
        excluded = np.zeros_like(self.region)
        excluded[:, :130] = True
        with patch.object(
            blend, "predict", return_value=np.ones_like(self.region, float)
        ):
            weight, mask = blend.candidate(None, self.image, excluded, self.region)
            self.assertGreater(weight, 0)
            self.assertTrue(mask[85, 145])
            self.assertFalse(mask[excluded].any())
            self.assertFalse(mask[~self.region].any())
            self.assertEqual(
                blend.candidate(None, self.image, self.region, self.region), (0, None)
            )

    def test_only_confident_faint_candidates_replace_an_alarm(self):
        prior = ~self.region

        def resolve(score):
            return blend.resolve(prior, self.image, (score, self.region), 100, 110)

        self.assertIs(resolve(100), prior)
        self.assertIs(resolve(101), self.region)
        self.image[self.region] = 180
        self.assertIs(resolve(101), prior)
        self.assertIs(
            blend.resolve(prior & False, self.image, (101, self.region), 100, 110),
            self.region,
        )
