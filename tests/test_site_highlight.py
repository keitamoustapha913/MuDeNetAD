import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_exposure import Support
from normal_parts.site_highlight import Highlight, fit, scores, strongest, tiles
from normal_parts.site_highlight_check import edit
from normal_parts.site_shine import Shine


class HighlightTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((96, 128, 3), 150, "B")
        region = np.zeros(self.image.shape[:2], bool)
        region[10:90, 17:105] = True
        self.support = Support(region, 64, 100)

    def test_patch_centers_use_original_coordinates(self):
        self.image[42, 49] = 180
        a, points = tiles(self.image, self.support)
        self.assertIn([42, 49], points.tolist())
        np.testing.assert_array_equal(a[:, 12, 12], self.image[tuple(points.T)][:, 0])
        self.image[42, 49] = 0
        _, points = tiles(self.image, self.support)
        self.assertTrue((np.linalg.norm(points - [42, 49], axis=1) > 16).all())

    def test_average_three_but_keep_best_center(self):
        points = np.arange(8).reshape(4, 2)
        self.assertEqual(strongest(np.array([1, 6, 3, 0]), points), (10 / 3, (2, 3)))
        self.assertIsNone(strongest(np.ones(2), points[:2])[1])

    def test_no_visible_patches(self):
        self.support.region[:] = False
        self.assertIsNone(Highlight.learn([self.image], [self.image], self.support, 42))

    def test_reproducible_learning_preserves_torch_state(self):
        a, _ = tiles(self.image, self.support)
        state = torch.get_rng_state()
        result = scores(fit(a, 42, steps=2), a)
        np.testing.assert_array_equal(result, scores(fit(a, 42, steps=2), a))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_synthetic_edit_keeps_input_and_tapers(self):
        out = edit(self.image, (42, 49), np.random.default_rng(42))
        self.assertTrue((self.image == 150).all())
        self.assertGreater(out[42, 49, 0], 150)
        self.assertTrue((out[42, 65] == 150).all())

    def test_learned_warning_bypasses_direct_peak(self):
        model = Shine(self.support, 1, None, None, Highlight(None, 1))
        empty = np.zeros(self.image.shape[:2], bool)
        with (
            patch.object(Highlight, "peak", return_value=(1, (42, 49))),
            patch("normal_parts.site_shine.peak") as direct,
        ):
            self.assertIs(model.predict(self.image, empty), empty)
            direct.assert_not_called()
