import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_surface_loss as loss


class SurfaceLossTest(unittest.TestCase):
    def setUp(self):
        self.row = (np.ones(2), np.array([57, 85]), np.zeros((2, 49, 106), "B"))
        self.span = SimpleNamespace(
            limits=(np.array([57, 85]), 7, 2), dense=(None, None, None, 18)
        )

    def test_training_is_repeatable_and_keeps_caller_rng(self):
        state = torch.random.get_rng_state()
        first = loss.fit(self.row, 7, steps=2)
        second = loss.fit(self.row, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        self.row[0][:] = 0
        self.assertIsNone(loss.fit(self.row, 7, steps=2))

    def test_reject_wide_or_unreliable_parts_and_endpoints(self):
        net = torch.nn.Conv2d(1, 1, 1)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.ones_(net.bias)
        self.row[2][0, 15:35, :] = 200
        field, _ = loss.measure(net, self.row, self.span, 100)
        self.assertFalse(np.isfinite(field[0, 0]).any())
        self.assertTrue(np.isfinite(field[0, 1, :, 40]).all())
        self.assertFalse(np.isfinite(field[0, 1, :, [0, 84]]).any())
        self.row[1][1] = 70
        field, _ = loss.measure(net, self.row, self.span, 100)
        self.assertFalse(np.isfinite(field).any())

    def test_project_selected_component_only(self):
        y, x = np.indices((49, 106))
        grid = np.stack([x * 2 + 10, y + 5], -1).astype("f")
        raw = np.full(x.shape, -1.0)
        raw[20:30, 40:45] = 1
        raw[20:30, 70:75] = 1
        out = loss.project(grid, raw, (25, 42), (80, 240), 18)
        self.assertTrue(out[30, 94])
        self.assertFalse(out[30, 154])
        self.assertFalse(loss.project(grid, raw, (0, 0), out.shape, 18).any())

    def test_skip_existing_warning_and_strict_threshold(self):
        prior = np.eye(10, dtype=bool)
        review = loss.SurfaceLoss(None, 1.0, 100)
        with (
            patch.object(loss, "sample", return_value=(*self.row, None)) as sample,
            patch.object(
                loss, "measure", return_value=(np.ones((1, 2, 19, 106)), None)
            ),
        ):
            self.assertIs(review.predict(self.span, None, prior), prior)
            sample.assert_not_called()
            blank = np.zeros_like(prior)
            self.assertIs(review.predict(self.span, None, blank), blank)

    def test_log_brightness_boundary_tracks_illumination(self):
        pattern = np.zeros((49, 106), "B")
        pattern[15:34] = 1
        self.span.dense = (None, None, None, 18, [pattern, pattern])
        self.assertIsNone(loss.brightness_split(self.row, self.span))
        for factor in (1, 2):
            self.row[2][:] = 25 * factor
            self.row[2][:, 15:34] = 100 * factor
            self.assertEqual(loss.brightness_split(self.row, self.span), 50 * factor)
