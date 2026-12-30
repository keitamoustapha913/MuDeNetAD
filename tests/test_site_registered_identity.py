import unittest

import numpy as np

from normal_parts import site_registered_identity as identity


class IdentityTests(unittest.TestCase):
    def test_translation_replicates_borders(self):
        image = np.arange(5)[None]
        np.testing.assert_array_equal(identity.translate(image, 2), [[0, 0, 0, 1, 2]])
        np.testing.assert_array_equal(identity.translate(image, -1), [[1, 2, 3, 4, 4]])

    def test_registration_uses_only_training_edges(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[10:50, 17:41] = 220
        image[30:40, 29:34] = 10
        images = np.stack(
            [image, image, identity.translate(image, 5), identity.translate(image, -4)]
        )
        aligned, shifts = identity.register(images, 2)
        np.testing.assert_array_equal(shifts, [0, 0, 5, -4])
        np.testing.assert_array_equal(aligned[2], image)
        np.testing.assert_array_equal(aligned[3], image)

    def test_exterior_change_keeps_local_warning(self):
        imgs = np.zeros((4, 64, 64, 3), np.uint8)
        region = np.zeros((64, 64), bool)
        region[20:40, 20:40] = True
        imgs[2, 25:30, 25:30] = 255
        imgs[3, 5:14, 5:14] = 255
        np.testing.assert_array_equal(
            identity.ordinary_exterior(imgs, region, 1, 1), [True, False]
        )

    def test_two_site_requirement(self):
        images = np.zeros((2, 128, 128, 3), np.uint8)
        masks = identity.compare(
            images, images, images, np.zeros((2, 3, 4)), np.ones(2, bool), 42
        )
        self.assertEqual(masks.shape, (2, len(identity.POLICIES) - 1, 128, 128))
        self.assertFalse(masks.any())

    def test_priority_and_fallback_per_policy(self):
        before = np.array([[10, 10, 5]])
        candidates = np.array([[[0, 10, 0], [12, 10, 7]]])
        np.testing.assert_array_equal(
            identity.combine(before, candidates),
            [[[10, 10, 5], [10, 10, 5], [12, 10, 7]]],
        )
