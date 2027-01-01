import unittest

import numpy as np
import torch

from moving_erasure import candidate_masks, corrupt, estimates, train_repair


class ErasureTests(unittest.TestCase):
    def test_targets_confined_to_material(self):
        mask = torch.zeros(24, 24)
        mask[:, 5:10] = 1
        images = torch.ones(16, 3, 24, 24)
        x, y = corrupt(images, mask)
        torch.testing.assert_close(x[:4], images[:4])
        self.assertTrue((y <= mask).all())
        self.assertFalse(y[:4].any())

    def test_rotated_predictions_follow_crop(self):
        x = torch.randn(8, 3, 24, 24)
        state = torch.get_rng_state()
        net = train_repair(x, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        crops = x.mean(1).reshape(2, 4, 24, 24)
        original = estimates(net, crops)
        rotated = estimates(net, crops.rot90(1, (-1, -2)))
        np.testing.assert_allclose(
            rotated, np.rot90(original, axes=(-1, -2)), atol=1e-6
        )

    def test_low_center_response_abstains(self):
        points = np.array([[8, 8, 1.0]])
        template = np.ones((24, 24))
        self.assertFalse(
            candidate_masks((16, 16), points, template[None], 0, 1, template, 7)
        )

    def test_confirmation_requires_weak_but_detectable_center(self):
        points = np.array([[8, 8, 2.0]])
        template = np.ones((24, 24))
        for weak, expected in [(2, False), (3, True)]:
            result = candidate_masks(
                (16, 16), points, template[None], 0, 1, template, 7, weak
            )
            self.assertIn("whole", result)
            self.assertEqual("confirmed" in result, expected)

    def test_refine_preserves_unconfirmed_predictions(self):
        from unittest.mock import Mock

        from moving_erasure import Review

        previous = np.ones((4, 4), bool)
        image = np.zeros((4, 4, 3), np.uint8)
        review = Mock(shape=previous.shape)
        review.predict.return_value = {"erased": ~previous}
        self.assertIs(Review.refine(review, image, previous), previous)
        review.predict.return_value = {"confirmed": ~previous}
        self.assertFalse(Review.refine(review, image, previous).any())
