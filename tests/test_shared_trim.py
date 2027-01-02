import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_trim import (
    Inspector,
    Side,
    Surface,
    Trim,
    confirmed,
    inputs,
    outline,
    predict,
    profile,
    stable,
    train,
)


class TrimTest(unittest.TestCase):
    def test_requires_consistent_visible_margin(self):
        z = np.full((96, 300), 12, "f")
        z[-1, 130] = 23
        self.assertFalse(stable(z)[130])
        self.assertTrue(stable(z)[129])
        self.assertIsNone(stable(np.zeros_like(z)))
        z[::2] += 10
        self.assertIsNone(stable(z))

    def test_translation_cancelled_before_examining_notch(self):
        mask = np.ones(300, bool)
        mask[-2:] = False
        side = Side(0, 100, np.full(300, 10, "f"), mask)
        z = np.full(300, 13, "f")
        z[30:37] += 6
        z[-1] += 15
        row = side.residual(z)
        np.testing.assert_array_equal(np.flatnonzero(row), np.arange(30, 37))
        np.testing.assert_array_equal(row[30:37], 6)
        self.assertEqual(inputs(row).shape, (5, 300))

    def test_rotate_back_and_grow_only_triggered_gap(self):
        for k in range(4):
            image = np.zeros((80, 100), "B")
            view = np.rot90(image, k)
            view[8:] = 200
            view[8:16, 25:34] = 0
            view[8:11, 43:47] = 0
            z = profile(image, k, 100)
            result = outline(image.shape, k, z, z - 8, 6)
            self.assertEqual(image.shape, result.shape)
            self.assertTrue(np.rot90(result, k)[8:16, 25:34].all())
            self.assertFalse(np.rot90(result, k)[:, 43:47].any())

    def test_confirmation_does_not_accept_unrelated_gaps(self):
        direct = np.zeros((50, 50), bool)
        direct[:5, :5] = direct[-5:, -5:] = True
        learned = np.zeros_like(direct)
        learned[4:8, 4:8] = True
        accepted = confirmed(direct, learned)
        self.assertEqual(accepted.sum(), 25)
        self.assertTrue(accepted[:5, :5].all())

    def test_dark_line_needs_stable_support(self):
        image = np.full((80, 80), 240, "B")
        image[36:39, 25:50] = 130
        region = np.ones_like(image, bool)
        result = Surface(region, 140, 40).detect(image)
        self.assertTrue(result[37, 30])
        self.assertFalse(result[0, 0])
        self.assertFalse(Surface(~region, 140, 40).detect(image).any())
        rgb = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        surface = Surface.learn(np.stack([image]), [rgb], 100)
        self.assertFalse(surface.detect(image).any())

    def test_network_is_repeatable_and_keeps_rng(self):
        rows = [np.zeros(240, "f"), np.ones(260, "f")]
        before = torch.get_rng_state()
        a = train(rows, 7)
        b = train(rows, 7)
        torch.testing.assert_close(before, torch.get_rng_state())
        np.testing.assert_array_equal(predict(a, rows[0]), predict(b, rows[0]))

    def test_keep_existing_warnings_and_decline_flat_images(self):
        images = np.zeros((3, 200, 260, 3), "B")
        self.assertIsNone(Trim.learn(images, images, 42))
        prior = np.eye(10, dtype=bool)
        base = Mock()
        base.predict.return_value = prior
        trim = Trim([], None, None, None)
        self.assertIs(Inspector(base, trim).predict(None), prior)
        self.assertIs(Inspector(base, None).predict(None), prior)
