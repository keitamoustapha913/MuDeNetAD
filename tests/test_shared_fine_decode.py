import unittest

import numpy as np
import torch
from torch import nn

from normal_parts.shared_fine_decode import Detail, modify, predict, reduce_image
from normal_parts.shared_fine_decode_report import decisions


class FineDecodeTests(unittest.TestCase):
    def test_pixel_edit_is_local_and_reproducible(self):
        im = np.random.default_rng(42).integers(0, 256, (192, 192, 3), dtype=np.uint8)
        original = im.copy()
        for copy in (False, True):
            x, mask = modify(im, np.random.default_rng(7), copy)
            a, b = modify(im, np.random.default_rng(7), copy)
            np.testing.assert_array_equal(x, a)
            np.testing.assert_array_equal(mask, b)
            np.testing.assert_array_equal(x[~mask], im[~mask])
            self.assertTrue((x[mask] != im[mask]).any())
        np.testing.assert_array_equal(im, original)

    def test_detail_control_cannot_see_coarse_prediction(self):
        im = reduce_image(np.zeros((320, 640, 3), np.uint8))
        ref = Detail([im, im])
        layer = nn.Linear(23, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1)
        models = {"detail": layer, "joint": layer}
        before = predict(ref, models, im, torch.ones(24, 24))
        after = predict(ref, models, im, torch.full((24, 24), 2.0))
        torch.testing.assert_close(before[0], after[0])
        self.assertTrue((after[1] > before[1]).all())
        self.assertTrue(before.isfinite().all())

    def test_single_pixel_survives_only_fine_output(self):
        z = torch.full((2, 192, 192), -1.0)
        z[1, 35, 43] = 20
        old = torch.ones(24, 24, dtype=torch.bool)
        d = decisions(z, torch.zeros(2), old)
        self.assertEqual(d["joint"].sum(), 1)
        self.assertTrue(d["joint"][35, 43])
        self.assertFalse(d["joint_small"].any())
        self.assertFalse(d["detail"].any())
        self.assertFalse(d["small_prior"].any())

    def test_original_alarm_is_reused_independently(self):
        z = torch.ones(2, 192, 192)
        prior = torch.zeros(24, 24, dtype=torch.bool)
        d = decisions(z, torch.zeros(2), prior)
        self.assertTrue(d["joint"].all())
        self.assertTrue(d["joint_small"].all())
        self.assertFalse(d["joint_prior"].any())
        self.assertFalse(d["small_prior"].any())
