import unittest
from types import SimpleNamespace

import numpy as np
import torch

from moving_remainder import discover, mass, standardize, windows


class RemainderTests(unittest.TestCase):
    def test_intermittent_rank_is_excluded(self):
        observations = np.array(
            [[12, 10, 8, 1], [11, 10, 0, 0], [11, 10, 2, 1], [13, 10, 8, 1]]
        )
        self.assertEqual(discover(observations), 2)
        self.assertEqual(discover(np.zeros((4, 4))), 0)

    def test_brightness_correction_ignores_outside(self):
        frame = np.arange(20, dtype=np.float32).reshape(4, 5)
        region = frame > 4
        corrected = standardize(
            np.stack([frame, frame * 2 + 10]), SimpleNamespace(area=region)
        )
        np.testing.assert_allclose(corrected[0], corrected[1])
        self.assertFalse(corrected[:, ~region].any())

    def test_patch_sum_preserves_photo_identity(self):
        grids = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        np.testing.assert_array_equal(windows(grids, 1)[:, :, :, 1, 1], grids)
        model = torch.nn.Linear(9, 1)
        torch.nn.init.zeros_(model.weight)
        torch.nn.init.zeros_(model.bias)
        np.testing.assert_allclose(mass(model, grids, 1, 13), [0, 5])
