import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from normal_parts.shared_stroke_detail import (
    Inspector,
    Review,
    calibrate,
    coarse_mask,
    grow,
    matches,
    predict,
    targets,
    train,
)


class StrokeDetailTests(unittest.TestCase):
    def test_subpixel_channels_retain_every_offset(self):
        for i in range(2):
            for j in range(2):
                m = np.zeros((8, 8), bool)
                m[i::2, j::2] = True
                recovered = F.pixel_shuffle(targets([m], True), 2)[0, 0].numpy()
                np.testing.assert_array_equal(m, recovered)
                if i or j:
                    self.assertFalse(targets([m], False).any())

    def test_extension_preserves_core_and_rejects_detached_response(self):
        p = np.zeros((10, 10), bool)
        p[1, 2:4] = True
        z = np.zeros_like(p, "f")
        z[1:4, 3] = 1
        z[5:, 5:] = 1
        out = grow(p, z, 0.5)
        self.assertTrue(out[p].all())
        self.assertEqual(out.sum(), 4)
        self.assertFalse(grow(~np.ones_like(p), z, 0.5).any())

    def test_exact_grid_and_connected_regions_required(self):
        p = np.zeros((16, 16), bool)
        p[4:12, 4:12] = True
        c = coarse_mask(p)
        z = c.astype("f")
        self.assertTrue(matches(c, z))
        z[1, 3] = 1
        self.assertFalse(matches(c, z))
        self.assertFalse(matches(c, -z))
        p[0, 0] = True
        self.assertIsNone(coarse_mask(p))
        self.assertIsNone(coarse_mask(p[1:]))
        self.assertIsNone(coarse_mask(np.zeros_like(p)))

    def test_calibration_keeps_best_level_per_head(self):
        p = np.zeros((10, 10), bool)
        p[1, 2] = True
        t = p.copy()
        t[2, 2] = True
        z = t.astype("f")
        levels = calibrate([(p, [z, z + 1], t)])
        np.testing.assert_array_equal(levels, [0, 1])
        self.assertIsNone(calibrate([]))

    def test_backbone_stays_frozen_and_odd_sizes_are_cropped(self):
        net = nn.Sequential(nn.Conv2d(6, 16, 3, 2, 1), nn.Conv2d(16, 1, 1))
        images = [np.zeros((97, 99, 3), "B")]
        before = [v.detach().clone() for v in net.parameters()]
        head = train(net, images, 42, steps=1)
        _, result = predict(net, head, images)
        self.assertEqual(result.shape, (1, 97, 99))
        for a, b in zip(net.parameters(), before, strict=True):
            self.assertIsNone(a.grad)
            torch.testing.assert_close(a, b)

    def test_skip_missing_and_empty_warnings(self):
        p = np.zeros((16, 16), bool)
        base = Mock(review=None)
        base.predict.return_value = p
        with patch(
            "normal_parts.shared_stroke_detail.Previous.learn", return_value=base
        ):
            self.assertIs(Inspector.learn([], [], [], 42).predict(None), p)
        self.assertIs(Review(None, [None], [0, 0]).options(None, p)["full"], p)
