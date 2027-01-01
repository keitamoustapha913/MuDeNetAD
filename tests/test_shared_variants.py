import unittest

import numpy as np
import torch

from normal_parts.shared_variants import Variants, groups, parts, register


def scene(group, icon):
    image = np.zeros((80, 64, 3), np.uint8)
    image[8:72, 8:56, group] = 200
    image[24:56, 16:48] = 150
    image[8:15, 8:56, group] = 40
    image[34:46, 26:38] = 0
    image[34:46, 26:38, icon] = 200
    return image.repeat(4, 0).repeat(4, 1)


class TestVariants(unittest.TestCase):
    def test_find_group_count(self):
        images = np.array(
            [np.full((2, 2, 3), i * 60 + j) for i in range(3) for j in range(12)]
        )
        self.assertEqual(sorted(np.bincount(groups(images))), [12] * 3)
        self.assertIsNone(groups(np.zeros_like(images)))
        self.assertIsNone(groups(images[:2]))

    def test_reject_unenclosed_patch(self):
        field = np.zeros((80, 64), "f")
        field[5:45, 4:36] = 70
        field[55:65, 40:50] = 70
        self.assertIsNone(parts(field))

    def test_translation_reversible(self):
        x = np.roll(scene(0, 0), 12, axis=1)
        aligned, shift = register(x)
        np.testing.assert_array_equal(
            np.roll(aligned, -np.array(shift), axis=(0, 1)), x[::4, ::4]
        )

    def test_learn_combination(self):
        images = [scene(i, i) for i in range(3)] * 8
        rng = torch.get_rng_state()
        model = Variants.learn(images, images[:3], 42)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIsNotNone(model)
        prior = np.zeros(images[0].shape[:2], bool)
        for im in images[:3]:
            self.assertFalse(model.options(im, prior)["complete"].any())
        result = model.options(scene(0, 1), prior)
        self.assertTrue(result["complete"][40, 60])
        self.assertFalse(result["complete"][5, 5])
        self.assertFalse(prior.any())
