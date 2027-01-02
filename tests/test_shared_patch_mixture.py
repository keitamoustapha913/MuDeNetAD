import unittest

import numpy as np
import torch

from normal_parts.shared_patch_mixture import blend, corrupt, features, scores, train
from normal_parts.shared_patch_mixture_report import measure, summarize


class PatchMixtureTest(unittest.TestCase):
    def test_blending_includes_contrast_between_materials(self):
        a, b = torch.tensor([2.0, 4.0, 6.0]), torch.tensor([7.0, 9.0])
        mean, std = blend(
            a.mean(), a.std(correction=0), b.mean(), b.std(correction=0), 0.4
        )
        together = torch.cat((a, b))
        torch.testing.assert_close(mean, together.mean())
        torch.testing.assert_close(std, together.std(correction=0))

    def test_flat_patch_and_position(self):
        x = features(np.full((80, 120, 3), 128, np.uint8))
        self.assertEqual(x.shape, (20, 30, 23))
        np.testing.assert_array_equal(x[:, :, 5:], 0)
        np.testing.assert_array_equal(x[0, 0, 3:5], [-2, -2])
        np.testing.assert_array_equal(x[-1, -1, 3:5], [2, 2])

    def test_synthetic_patch_keeps_receiver_position(self):
        x = torch.arange(8 * 23, dtype=torch.float).reshape(8, 23)
        saved = x.clone()
        y = corrupt(x, True)
        torch.testing.assert_close(x, saved)
        torch.testing.assert_close(x[:, 3:5], y[:, 3:5])
        self.assertTrue(torch.isfinite(y).all())
        self.assertFalse(torch.equal(x[:, :3], y[:, :3]))

    def test_shuffle_retains_suffix(self):
        x = torch.arange(8 * 23).reshape(8, 23)
        y = corrupt(x, False)
        for i, k in enumerate((3, 5, 11, 17)):
            torch.testing.assert_close(y[2 * i, :k], x[2 * i - 1, :k])
            torch.testing.assert_close(y[2 * i, k:], x[2 * i, k:])

    def test_repeated_training_and_rng(self):
        image = np.random.default_rng(42).integers(
            256, size=(60, 80, 3), dtype=np.uint8
        )
        x = torch.from_numpy(features(image).reshape(-1, 23))
        state = torch.get_rng_state()
        nets = [train(x, 7, True, steps=2) for _ in range(2)]
        torch.testing.assert_close(state, torch.get_rng_state())
        a, b = scores(nets, image)
        np.testing.assert_array_equal(a, b)

    def test_peak_hit_does_not_imply_warning_and_false_alarms_cost_pixels(self):
        field = np.float32([[1, 0], [0, 0]])
        truth = field > 0
        rows = [
            measure(field, truth, 1),
            measure(field, truth, 0),
            measure(field, ~np.ones_like(truth), 0),
        ]
        self.assertEqual(summarize(rows), (2, 1, 2, 1, 1, "50.000", "50.000"))
