from unittest import TestCase

import numpy as np
import torch

from normal_parts.axial_detail import fit
from normal_parts.paired_ends import pair


class PairedEndsTests(TestCase):
    def test_pairs_within_component(self):
        views = np.arange(4).reshape(4, 1, 1, 1)
        np.testing.assert_array_equal(
            pair(views)[:, 0, 0], [[0, 1], [1, 0], [2, 3], [3, 2]]
        )
        with self.assertRaises(ValueError):
            pair(views[:3])

    def test_training_and_inference_channels_agree(self):
        views = np.random.default_rng(42).integers(
            256, size=(4, 48, 64, 3), dtype=np.uint8
        )
        for paired in (False, True):
            net = fit(views, 39, [0, 3], 42, steps=1, paired=paired)
            x = pair(views) if paired else views
            self.assertEqual(net(torch.from_numpy(x)).shape, (4, 24, 32))
