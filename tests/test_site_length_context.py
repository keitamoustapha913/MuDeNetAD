import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts import site_length_context as review


class LengthContextTests(unittest.TestCase):
    def setUp(self):
        self.pair = np.array(
            [[0.9, 0.7, 12.0, 12.0, 0.0, 20.0], [0.6, 0.9, 12.0, 29.0, 0.0, 30.0]]
        )
        self.image = np.zeros((81, 101, 3), "B")

    def test_midpoint_respects_direction_and_bounds(self):
        mask = np.zeros((40, 50), "B")
        mask[12, 22] = 1
        mask[29, 27] = 2
        self.assertEqual([review.label_at_center(mask, p) for p in self.pair], [1, 2])
        self.pair[:, 4] = 180
        mask[29, -3] = 1
        self.assertEqual(review.label_at_center(mask, self.pair[1]), 0)

    def test_single_length_does_not_train_a_classifier(self):
        self.assertIsNone(
            review.classifier(
                [self.image[:, :, 0]],
                [self.pair],
                [np.ones(self.image.shape[:2], "B")],
                [20, 30],
                8,
                42,
            )
        )

    def test_only_shorten_existing_warnings_when_both_parts_agree(self):
        model = review.Review(
            [20, 30], 8, Mock(return_value=torch.full((2, 1), 10.0)), [], 0, None, 2, 5
        )
        args = self.image, self.pair, None, None
        self.assertEqual(model.predict(*args, False), (None,) * 3)
        tips = model.predict(*args, True)[0]
        self.assertEqual(tips.shape, self.image.shape[:2])
        self.assertTrue(tips.any())
        self.assertFalse(tips[24, 24])

    def test_texture_bank_and_local_projection(self):
        z = review.texture(self.image, self.pair[0], [20, 30], 8)
        trees = review.references(np.tile(z, (3, 2, 1, 1)))
        dist = review.distances(trees, z)
        self.assertTrue(np.all(dist == 0))
        dist[2] = 3
        mask = review.outline(self.image.shape[:2], self.pair[0], dist, 2, 8)
        self.assertTrue(mask[24, 36])
        self.assertFalse(mask[24, 24])
        self.assertFalse(review.outline(mask.shape, self.pair[0], dist, 3, 8).any())

    def test_opening_requires_visible_exterior_and_high_residual(self):
        self.pair[:, :2] = 0
        core = Mock(limit=2.0)
        core.scores.return_value = np.array([-1, 1]), np.array([5, 1.1])
        net = Mock(return_value=torch.tensor([[-10.0], [10.0]]))
        model = review.Review([20, 30], 8, net, [], 0, core, 2, 5)
        args = (
            self.image,
            self.pair,
            np.array([[1, 10, 10], [1, 30, 30]]),
            np.empty(2),
            False,
        )
        mask = model.predict(*args)[-1]
        self.assertTrue(mask[30, 30])
        self.assertFalse(mask[10, 10])
        core.limit = 3
        self.assertEqual(model.predict(*args), (None,) * 3)
