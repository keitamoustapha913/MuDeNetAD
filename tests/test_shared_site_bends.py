import unittest

import numpy as np
import torch

from normal_parts.shared_site_bends import (
    features,
    patches,
    predictions,
    restore,
    scale,
    train,
    windows,
)


class SiteBendTest(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((40, 40), bool)
        self.region[19:21, 25:] = True
        self.region |= self.region[::-1, ::-1].copy()

    def test_round_trip_both_ends(self):
        image = np.zeros((40, 40, 3), "B")
        matrix = np.eye(2, 3)
        for flip in (0, 1):
            image.fill(0)
            image[(18, 29) if not flip else (21, 10)] = 255
            pair = patches(image, [(None, None, matrix)], self.region)
            expected = image[:, :, 0] > 0
            local = pair[0, flip, :, :, 0] > 0
            self.assertTrue(local.any())
            np.testing.assert_array_equal(
                restore(local, flip, self.region, matrix, expected.shape), expected
            )

    def test_gray_keeps_brightness(self):
        bank = np.random.default_rng(42).integers(0, 255, (4, 2, 15, 15, 3), dtype="B")
        limits = scale(bank)
        gray = features(bank, limits, True)
        color = features(bank, limits)
        torch.testing.assert_close(gray[:, :, 0], color[:, :, 0])
        torch.testing.assert_close(gray[:, :, 0], gray[:, :, 1])
        self.assertFalse(torch.equal(color[:, :, 0], color[:, :, 1]))

    def test_short_region(self):
        mask = np.zeros_like(self.region)
        mask[:, -2:] = True
        with self.assertRaises(ValueError):
            windows(mask)

    def test_repeated_training_and_orientation(self):
        x = torch.zeros((3, 2, 2, 15, 15))
        x[:, 1, :, 7, :] = 1
        a = predictions(x, train(x, 7, steps=2))
        b = predictions(x, train(x, 7, steps=2))
        np.testing.assert_array_equal(a[0], [1, 1, 1])
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2]["network"], b[2]["network"])

    def test_both_ends_can_suppress_an_alarm(self):
        class Fake(torch.nn.Module):
            def forward(self, x):
                z = torch.zeros(len(x), 228)
                z[:, 0] = 1
                z[:, 1] = x[:, 0, 7, 0] * 3
                return z

        x = torch.zeros(1, 2, 2, 15, 15)
        x[:, 0, :, 7, :] = 1
        _, _, scores = predictions(x, Fake())
        self.assertEqual(scores["network"].item(), 2.0)
        self.assertEqual(scores["both"].item(), -1.0)
