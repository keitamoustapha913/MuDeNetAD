import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.motif_zoom import (
    choose,
    example,
    limits_from,
    outlines,
    predict,
    prototype,
    scan,
    train_zoom,
)
from normal_parts.motif_zoom_results import compare


class ZoomTests(unittest.TestCase):
    def setUp(self):
        self.tile = np.zeros((48, 48), "B")
        self.tile[6:42, 6:42] = 180
        self.tile[16:32, 16:32] = 0
        self.gray = np.zeros((180, 240), "B")
        self.gray[48:144, 64:160] = cv.resize(self.tile, (96, 96))

    def test_scale_and_location_from_pixels(self):
        match = scan(self.gray, self.tile)
        self.assertGreater(match[0], 0.99)
        np.testing.assert_allclose(match[1:], [2, 111.5, 95.5])
        net = Mock()
        net.raw.return_value = np.full((32, 32), -1, "f")
        masks = outlines(self.gray, self.tile, net, match)
        self.assertFalse(masks["fixed"][95, 111])
        self.assertTrue(masks["fixed"][95, 85])
        self.assertFalse(masks["expanded"].any())
        prior = self.gray > 0
        self.assertIs(predict(self.gray, self.tile, net, (0.1, 0.2), prior), prior)

    def test_validation_controls_ambiguous_scales(self):
        limits = limits_from([0.1] * 19 + [0.6])
        self.assertIsNone(choose(0.9, 2, 48, 0, limits))
        self.assertIsNone(choose(0.4, 1.5, 48, 4500, limits))
        self.assertIsNone(choose(0.4, 2, 48, 100000, limits))
        self.assertEqual(choose(0.4, 2, 48, 4500, limits), "expanded")
        self.assertIsNone(choose(0.4, 2, 48, 4500, limits, "strict"))
        self.assertEqual(choose(0.9, 1.5, 48, 4000, limits), "expanded")

    def test_training_is_local_and_repeatable(self):
        proto = prototype(self.tile)
        gray = self.gray[:64, :64].copy()
        a, t = example(gray, proto, np.random.default_rng(42))
        b, u = example(gray, proto, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(t, u)
        self.assertTrue(t.any())
        self.assertFalse(t.all())
        state = torch.get_rng_state()
        train_zoom([cv.cvtColor(gray, cv.COLOR_GRAY2BGR)], self.tile, 7, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            prototype(np.zeros_like(self.tile))
        with self.assertRaises(ValueError):
            limits_from([])
        with self.assertRaises(ValueError):
            scan(self.gray[:10], self.tile)
        with self.assertRaises(ValueError):
            compare({"n": {"k": [12, 5, 7]}}, {"n": {"images": {}}})
