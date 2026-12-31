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

    def test_learned_peak_supersedes_fixed_color_peak(self):
        values = np.zeros((2, 80, 9), "f")
        values[1, 25:34, 4] = 2
        values[0, 50:60, 5] = 3
        previous, pt = peak(values)
        learned, new = peak(values, torch.nn.Identity())
        self.assertEqual((previous, learned), (2.0, 3.0))
        self.assertTrue(25 <= pt[0] < 34 and pt[1] == 4)
        self.assertTrue(50 <= new[0] < 60 and new[1] == 5)

    def test_context_calibration_and_original_frame(self):
        view = np.zeros((30, 90, 3), "B")
        track = (np.arange(80), np.full(80, 15.0), 10)
        values = np.zeros((2, 80, 9), "f")
        values[0, 40:51, 4] = 2
        model = Scratch(1, None, 4, 2.0, torch.nn.Identity(), torch.nn.Identity())
        with (
            patch("normal_parts.path_scratch.paths.student.crop", return_value=None),
            patch("normal_parts.path_scratch.paths.discover", return_value=track),
            patch("normal_parts.path_scratch.fields", return_value=values),
        ):
            self.assertIsNone(model.propose(np.rot90(view, -1)))
            model.limit = 1.0
            mask = model.propose(np.rot90(view, -1))
        self.assertEqual(mask.shape, (90, 30))
        self.assertTrue(np.rot90(mask)[15, 40:51].all())
        self.assertEqual(mask.sum(), 11)
