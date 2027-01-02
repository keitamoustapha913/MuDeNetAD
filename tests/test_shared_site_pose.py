import unittest

import numpy as np
import torch

from normal_parts.shared_site_pose import pose, realign
from normal_parts.shared_site_pose_report import select


class SitePoseTest(unittest.TestCase):
    def test_move_both_images_by_the_observed_center(self):
        target = torch.zeros(1, 20, 20)
        target[:, 8:12, 4:16] = 1
        observed = target.clone()
        observed[:, :, 4:8] = 0
        x, y = realign(observed, target, rotate=False)
        torch.testing.assert_close(x, observed.roll(-2, 2))
        torch.testing.assert_close(y, target.roll(-2, 2))
        self.assertAlmostEqual((y - x).sum().item(), 16, places=4)
        torch.testing.assert_close(pose(x), torch.eye(2, 3)[None], atol=1e-6, rtol=0)

    def test_rotate_a_vertical_part(self):
        x = torch.zeros(1, 24, 24)
        x[:, 4:20, 10:14] = 1
        a, b = realign(x, x)
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a, x.transpose(1, 2), atol=1e-5, rtol=0)

    def test_finite_empty_and_reject_non_square(self):
        empty = torch.zeros(1, 16, 16)
        self.assertTrue(pose(empty).isfinite().all())
        with self.assertRaises(ValueError):
            pose(empty[:, :, :8])

    def test_alarm_controls_index_and_threshold(self):
        items = [(None, None, np.eye(2, 3))] * 2
        masks = np.zeros((2, 4, 4), "B")
        masks[0, 0, 0] = masks[1, 3, 3] = 1
        values = {
            "alarm": (np.array([0.8, 0.2]), None),
            "outline": (np.array([0.1, 0.9]), masks),
        }

        def choose(limit):
            return select(values, items, {"alarm": limit}, (4, 4), "alarm", "outline")

        self.assertFalse(choose(0.8).any())
        np.testing.assert_array_equal(choose(0.7), masks[0])
        self.assertFalse(select({}, [], {}, (4, 4), "alarm", "outline").any())
