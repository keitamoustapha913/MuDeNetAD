import unittest

import numpy as np
import torch

from normal_parts import site_profile_completion as profile


class ProfileCompletionTest(unittest.TestCase):
    def test_change_in_hidden_member_cannot_affect_own_prediction(self):
        net = torch.nn.Linear(4, 1)
        train = profile.occupancy(np.tile([[3, 8], [8, 3]], (10, 1)), 12)
        cases = profile.occupancy([[4, 8], [7, 8], [8, 4]], 12)
        predicted = profile.complete(train, cases, net)
        np.testing.assert_allclose(predicted[0, 0], predicted[1, 0])
        np.testing.assert_allclose(predicted[0], predicted[2, ::-1])

    def test_partial_width_and_off_image_interval(self):
        y, x = np.mgrid[:7, :16]
        grid = np.stack([x, y], 2)[None]
        silhouette = np.zeros((7, 16), bool)
        silhouette[2:5, :10] = True
        changed = np.zeros((1, 16), bool)
        changed[0, 12:] = True
        mask = profile.project(grid, changed, [silhouette], (7, 14))
        expected = np.zeros_like(mask)
        expected[2:5, 12:] = True
        np.testing.assert_array_equal(mask, expected)

    def test_no_change_gives_blank(self):
        self.assertFalse(
            profile.project(
                np.zeros((2, 6, 9, 2)),
                np.zeros((2, 9), bool),
                [np.ones((6, 9))],
                (12, 12),
            ).any()
        )

    def test_synthetic_calibration_separates_by_method(self):
        clean = np.zeros((2, 2, 2, 9), bool)
        clean[:, 0, 0, :2] = True
        clean[:, 1, 0, :4] = True
        edited = np.ones_like(clean)
        np.testing.assert_array_equal(profile.calibrate(clean, edited), [2, 4])

    def test_incomplete_teacher_sets_decline(self):
        self.assertIsNone(profile.fit([], [10, 20], 42))
        self.assertIsNone(profile.fit([None], [10, 20, 30], 42))

    def test_duplicate_is_invisible_to_local_control(self):
        pairs = np.zeros((20, 2, 2, 2))
        pairs[:, :, 1, 0] = [1.05, 2.05]
        records = [(None, np.array([9, 9]), None)]
        changed = profile.changes(pairs, 1.0, records, torch.nn.Linear(4, 1), 24)
        self.assertFalse(changed[0, 0].any())
        self.assertEqual(changed[0, 2].sum(), 20)
