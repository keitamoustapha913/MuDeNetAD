import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_surface_coating as coating


class SurfaceCoatingTest(unittest.TestCase):
    def setUp(self):
        self.z = np.full((30, 32), -5.0, "f")
        self.z[3:7, 4:8] = 2
        self.features = np.full((*self.z.shape, 3), [160, 5, 12], "f")
        self.limits = (10, 20, 3)

    def test_select_textured_region(self):
        weight, mask = coating.candidate(self.z, self.features, self.limits)
        self.assertEqual(weight, 64)
        np.testing.assert_array_equal(mask, self.z > 0)
        for values in ([160, 5, 4], [160, 5, 30], [160, -4, 12], [80, 5, 12]):
            self.features[:] = values
            self.assertEqual(
                coating.candidate(self.z, self.features, self.limits), (0, None)
            )

    def test_broad_change_does_not_fall_back_to_small_fragment(self):
        self.z[12:16, 1:25] = 2
        self.assertEqual(
            coating.candidate(self.z, self.features, self.limits), (0, None)
        )

    def test_preserve_size_and_prior(self):
        image = np.zeros((89, 95, 3), "B")
        with (
            patch.object(coating, "score", return_value=self.z),
            patch.object(coating, "appearance", return_value=self.features),
        ):
            model = (None, self.limits, 63)
            mask = coating.propose(model, image, 0)
            self.assertEqual(mask.shape, image.shape[:2])
            self.assertTrue(mask[10, 14])
            self.assertIsNone(coating.propose(model, image, 500))
            self.assertIsNone(coating.propose((None, self.limits, 64), image, 0))

    def test_dark_images_decline(self):
        images = np.zeros((4, 80, 80, 3), "B")
        self.assertIsNone(coating.samples(images))
        self.assertIsNone(coating.fit(images, images))

    def test_training_repeatable_and_local(self):
        images = np.full((3, 80, 80, 3), 180, "B")
        data = coating.samples(images)
        self.assertEqual(data.shape, (240, 3, 17, 17))
        before = torch.get_rng_state()
        first = coating.train(data, 7, steps=2)
        second = coating.train(data, 7, steps=2)
        torch.testing.assert_close(torch.get_rng_state(), before)
        np.testing.assert_array_equal(
            coating.score(first, images[0]), coating.score(second, images[0])
        )
