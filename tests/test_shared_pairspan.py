import unittest

import numpy as np
import torch

from normal_parts.shared_pairspan import PairSpan


def scene(*centers):
    image = np.zeros((80, 160, 3), np.uint8)
    for x in centers:
        image[32:48, x - 7 : x + 7, 2] = 255
    return image


class TestPairSpan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = [scene(35 + i, 125 - i) for i in range(-4, 5)]
        cls.model = PairSpan.learn(cls.images, [scene(34, 126)], 42)

    def test_selective(self):
        for image in (scene(), scene(25), scene(25, 75, 125)):
            self.assertIsNone(PairSpan.learn([image], [], 42))
        self.assertIsNone(PairSpan.learn(self.images, [scene(35)], 42))

    def test_global_mask_only_for_contraction_or_absence(self):
        prior = np.eye(80, 160, dtype=bool)
        for image in (scene(65, 95), scene()):
            result = self.model.options(image, prior)
            self.assertTrue(result["complete"].all())
            self.assertEqual(result["absence"].all(), not image.any())
        for image in [*self.images, scene(35), scene(35, 80, 125)]:
            np.testing.assert_array_equal(
                self.model.options(image, prior)["complete"], prior
            )
        self.assertEqual(prior.sum(), 80)

    def test_reciprocal_and_repeatable(self):
        state = torch.get_rng_state()
        again = PairSpan.learn(self.images, [scene(34, 126)], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        p = self.model.points(scene(62, 95))
        self.assertAlmostEqual(self.model.shortfall(p), again.shortfall(p[::-1].copy()))
