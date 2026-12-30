import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_profile_direction as direction


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 240, 3), "B")
        self.points = np.array([[110, 60], [132, 60]])
        self.scale = 10
        _, grid = direction.dense.sample(
            self.image, self.points, self.scale, np.zeros((2, 1)), compact=False
        )
        self.record = (None, np.array([100, 85]), grid[:, 0])
        pattern = np.zeros((49, 106), "B")
        pattern[18:31] = 1
        self.detector = (None, None, None, self.scale, [pattern, pattern])

    def test_only_occupied_columns_can_cross(self):
        np.testing.assert_array_equal(
            direction.conflict(self.record, self.scale), [True, False]
        )
        self.record[1][0] = 10
        self.assertFalse(direction.conflict(self.record, self.scale).any())

    def test_missing_interval_is_projected_away_from_neighbor(self):
        scores = torch.zeros(2, 120, 1)
        scores[0, 60] = 1

        def redirect(ends):
            with patch.object(direction.dense, "measure", return_value=np.array(ends)):
                return direction.redirect(
                    self.image,
                    self.record,
                    self.detector,
                    lambda x: scores,
                    np.array([58, 85]),
                )

        mask = redirect([39, 85])
        self.assertTrue(mask[60, 65])
        self.assertFalse(mask[:, 80:].any())
        self.assertIsNone(redirect([58, 85]))
        self.assertIsNone(redirect([39, 65]))
        scores.zero_()
        self.assertIsNone(redirect([39, 85]))

    def test_fit_preserves_rng_and_scores_rotations(self):
        pairs = np.array([[[[30, 50], [90, 50]], [[160, 90], [80, 90]]]])
        state = torch.get_rng_state()
        net = direction.direction([self.image], pairs, self.scale, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = direction.views(self.image, self.points, self.scale)
        self.assertEqual(net(x).shape, (2, 120, 1))
