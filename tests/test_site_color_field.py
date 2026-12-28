import unittest

import numpy as np
import torch

from normal_parts.site_color_field import (
    calibrate,
    distort,
    field,
    fit,
    maps,
    planes,
    shift,
)
from normal_parts.site_color_field_check import check


class ColorFieldTest(unittest.TestCase):
    def setUp(self):
        self.patches = np.full((4, 64, 64, 3), [40, 110, 210], dtype="B")

    def test_self_supervised_masks_and_inputs(self):
        altered, mask = distort(self.patches, np.random.default_rng(42))
        np.testing.assert_array_equal(mask, (altered != self.patches).any(-1))
        self.assertTrue(mask.any())
        self.assertTrue((self.patches[..., 0] == 40).all())
        mono = np.ones_like(self.patches)
        self.assertFalse(distort(mono, np.random.default_rng(42))[1].any())
        self.assertTrue((planes(mono)[:, 1:] == 0).all())

    def test_color_jitter_is_global_per_patch_and_does_not_wrap(self):
        x = self.patches.copy()
        x[:, 0] = 0
        x[:, 1] = 255
        y = shift(x, np.random.default_rng(78))
        self.assertLessEqual(y[:, 0].max(), 5)
        self.assertGreaterEqual(y[:, 1].min(), 250)
        diff = y[:, 2:].astype(int) - x[:, 2:]
        self.assertTrue((diff == diff[:, 0:1, 0:1]).all())
        self.assertTrue(diff.any())

    def test_same_network_on_crops_and_whole_images(self):
        state = torch.get_rng_state()
        model = fit(self.patches, 42, steps=2, jitter=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        score = field(model, self.patches[0])
        self.assertTrue(np.isneginf(score[:7]).all())
        self.assertTrue(np.isfinite(score[7:-7, 7:-7]).all())
        self.assertEqual(calibrate(model, self.patches), score.max())
        np.testing.assert_allclose(
            maps(model, self.patches)[0], score[10:-10, 10:-10], atol=1e-6
        )
        results = list(check(model, self.patches, self.patches))
        self.assertEqual(
            [(r[0], r[1]) for r in results], [(0.5, 0), (1, 0), (1, 1), (1, 4)]
        )
        self.assertTrue(all(r[2] == 0 and r[3] == 4 for r in results))

    def test_normalization_does_not_update_on_test_crops(self):
        net = fit(self.patches, 42, steps=2, jitter=True, normalize=True)
        norms = [layer for layer in net if isinstance(layer, torch.nn.BatchNorm2d)]
        self.assertEqual(len(norms), 4)
        self.assertTrue(all(not m.training for m in norms))
        before = [m.running_mean.clone() for m in norms]
        maps(net, self.patches)
        for saved, layer in zip(before, norms, strict=True):
            torch.testing.assert_close(saved, layer.running_mean)
