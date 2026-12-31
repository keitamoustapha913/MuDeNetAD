import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.path_scratch import Scratch, fields, outline, peak, project


class ScratchTests(unittest.TestCase):
    def test_strip_color_loss_is_invariant_to_brightness_and_channel_order(self):
        image = np.full((90, 9, 3), [190, 120, 100], dtype="B")
        image[40:51, 4] = [120, 120, 120]
        image[60:70] += 12
        values = fields(image)
        np.testing.assert_allclose(fields(image[..., ::-1]), values, atol=1e-5)
        np.testing.assert_allclose(values[:, 60:70], 0, atol=1e-5)
        score, (y, x) = peak(values)
        self.assertAlmostEqual(score, 1.0, places=5)
        self.assertTrue(40 <= y < 51)
        self.assertEqual(x, 4)
        self.assertIsNone(fields(np.zeros_like(image)))
        self.assertIsNone(peak(values[:, :16]))
        self.assertIsNone(Scratch.fit(None, 42))

    def test_uniform_color_changes_are_not_narrow_damage(self):
        image = np.full((80, 9, 3), [190, 120, 100], dtype="B")
        image[25:40] = 100
        values = fields(image)
        self.assertGreater(values[0].max(), 0.9)
        self.assertEqual(peak(values)[0], 0)

    def test_keep_only_component_at_peak(self):
        values = np.zeros((2, 60, 9), "f")
        values[0, 20:30, 4] = 1
        values[0, 40:50, 4] = 1
        mask = outline(torch.nn.Identity(), values, (25, 4))
        self.assertEqual(mask.sum(), 10)
        self.assertTrue(mask[20, 4])
        self.assertIsNone(outline(torch.nn.Identity(), values, (34, 4)))

    def test_fractional_sample_and_frame_clipping(self):
        track = (np.arange(3), np.array([0.25, 2.0, 4.75]), 3)
        mask = project(np.ones((3, 1), bool), track, (5, 3))
        self.assertEqual(mask.sum(), 4)
        self.assertTrue(mask[0, 0] and mask[1, 0] and mask[2, 1] and mask[4, 2])

    def test_existing_warning_preserved(self):
        model = Scratch(1, None, 4, 0.5, None)
        prior = np.eye(10, dtype=bool)
        with patch.object(model, "propose", side_effect=AssertionError):
            self.assertIs(model.fill(None, prior), prior)
