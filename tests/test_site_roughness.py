import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_roughness import Roughness, measure, outline


class RoughnessTest(unittest.TestCase):
    def test_constant_surface_has_no_texture(self):
        color, peaks, field = measure(np.full((96, 96, 3), 120, "B"))
        np.testing.assert_allclose(color, 120 / 255)
        self.assertFalse(peaks.any())
        self.assertFalse(outline(field, 0).any())

    def test_follow_connected_peak(self):
        field = np.zeros((96, 96))
        field[47:50, 47:50] = 7
        field[48, 50:60] = 4
        field[48, 61:65] = 9
        self.assertEqual(outline(field, 0).sum(), 19)

    def test_calibration(self):
        rng = np.random.default_rng(42)
        x = rng.random((40, 3)).astype("f")
        y = x[:, [0, 1, 2, 1, 0]] * 2
        rows = list(zip(x, y))
        before = torch.get_rng_state()
        model = Roughness.calibrate(None, rows[:32], rows[32:], 42)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertLess(model.rmse[-1], model.rmse[0])
        self.assertTrue(np.all(y[:, None] - model.predict(x) <= model.limits))
        self.assertIsNone(Roughness.calibrate(None, rows, [], 42))

    @patch("normal_parts.site_roughness.crops")
    def test_only_replace_small_warning_on_positive_evidence(self, crops):
        model = Roughness(
            SimpleNamespace(scale=48), None, None, None, np.zeros((3, 5)), None
        )
        model.predict = lambda x: np.zeros((1, 3, 5))
        prior = np.zeros((150, 150), bool)
        prior[1, 1] = True
        crop = np.zeros((96, 96, 3), "B")
        crops.return_value = [((75, 75), crop)]
        self.assertTrue(all(m is prior for m in model.options(None, prior)))
        crop[48:56:2, 48:56] = 255
        masks = model.options(None, prior)
        for mask in masks:
            self.assertTrue(mask[75, 75])
            self.assertFalse(mask[1, 1])
        self.assertTrue(prior[1, 1])
        prior[:17, :17] = True
        self.assertTrue(all(m is prior for m in model.options(None, prior)))
