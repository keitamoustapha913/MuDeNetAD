import unittest

import numpy as np
import torch

from normal_parts.site_color_crops import check, crops, edit, scores
from normal_parts.site_color_transfer import fit, samples


class CropTest(unittest.TestCase):
    def setUp(self):
        self.patch = np.full((64, 64, 3), [40, 110, 210], dtype="B")

    def test_edit_preserves_input_and_excludes_unchanged_pixels(self):
        self.patch[32, 32] = 50
        changed, truth = edit(self.patch, 1)
        self.assertEqual(truth.sum(), 48)
        self.assertFalse(truth[32, 32])
        self.assertTrue((changed[truth] == 120).all())
        self.assertTrue((self.patch[truth, 0] == 40).all())
        np.testing.assert_array_equal(changed[~truth], self.patch[~truth])

    def test_direct_on_uniform_healthy_patches(self):
        patches = list(crops([self.patch] * 3, 25))
        alerts, dice = check(patches, patches, [], 1)
        self.assertEqual(alerts.tolist(), [0])
        self.assertEqual(dice.shape, (3, 1))
        self.assertTrue((dice > 0).all())
        with self.assertRaises(ValueError):
            check(patches, patches, [], 0)

    def test_unencoded_deep_network_has_one_shared_residual_path(self):
        x = samples([self.patch])
        state = torch.get_rng_state()
        _, model = fit(x, 7, "deep_delta")
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(
            [
                layer.out_features
                for layer in model.net
                if isinstance(layer, torch.nn.Linear)
            ],
            [24, 16, 1],
        )
        inp = torch.from_numpy(x[:, :3])
        self.assertIs(model.inputs(inp), inp)
        torch.testing.assert_close(model(inp), inp[:, :1] + model.net(inp))
        self.assertEqual(scores(self.patch, [model]).shape, (2, 44, 44))
