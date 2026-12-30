import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_exterior_patch as exposure


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((100, 140, 3), 100, "B")
        self.frame = (np.array([10, 10]), np.eye(2), np.array([120, 80]))

    def test_depth_tracks_rotated_frame(self):
        rotated = (
            np.array([130, 10]),
            np.array([[0, 1], [-1, 0]]),
            np.array([80, 120]),
        )
        with patch.object(
            exposure.site_enclosure, "frame", side_effect=[self.frame, rotated]
        ):
            d = exposure.depth(self.image)
            np.testing.assert_equal(d, exposure.depth(self.image))
        self.assertEqual(d[50, 70], 40)
        self.assertEqual(d[3, 70], -7)

    def test_only_connected_exposure_survives(self):
        d = np.full((100, 140), 20)
        d[:30] = 0
        z = np.zeros_like(d, bool)
        z[30:60, 30:60] = True
        z[30:60, 80:110] = True
        z[45, 60:80] = True
        seeds = np.zeros_like(z)
        seeds[45, 45] = True
        m = exposure.outline(z, d, seeds)
        self.assertTrue(m[45, 45])
        self.assertFalse(m[45, 95])
        self.assertFalse(m[:30].any())
        self.assertIsNone(exposure.outline(~z, d, seeds))

    def test_no_override_on_tie_or_missing_frame(self):
        with patch.object(
            exposure.site_enclosure, "frame", side_effect=[self.frame, None]
        ):
            for _ in range(2):
                self.assertEqual(
                    exposure.predict((None, 155), self.image), (None, None)
                )

    def test_fitting_requires_exterior_examples(self):
        with patch.object(exposure, "depth", return_value=np.full((100, 140), 30)):
            self.assertIsNone(exposure.train([self.image], 42))

    def test_control_and_learned_masks_can_disagree(self):
        self.image[40:60, 60:80] = 10
        net = torch.nn.Linear(4, 1)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.constant_(net.bias, -1)
        with patch.object(exposure.site_enclosure, "frame", return_value=self.frame):
            control, learned = exposure.predict((net, 220), self.image)
        self.assertTrue(control[50, 70])
        self.assertIsNone(learned)
