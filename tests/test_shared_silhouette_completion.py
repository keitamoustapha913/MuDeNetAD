import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_silhouette_completion import (
    Outline,
    field,
    gap,
    threshold,
    train,
)
from normal_parts.shared_silhouette_completion_report import probe


class SilhouetteTest(unittest.TestCase):
    def setUp(self):
        self.g = np.full((440, 640), 12, "B")
        self.g[48:392, 80:560] = 110

    def test_require_contrast_and_uniform_exterior(self):
        self.assertEqual(threshold([self.g]), 15)
        self.assertIsNone(threshold([np.zeros_like(self.g)]))
        self.g[:10] = 80
        self.assertIsNone(threshold([self.g]))

    def test_distance_sign_and_hole(self):
        m = (self.g > 15).astype("B")
        ref = cv.resize(field(m), (640, 440))
        self.assertLess(ref[10, 10], 0)
        self.assertGreater(ref[220, 320], 0)
        self.assertEqual(gap(m, ref)[0], 0)
        m[100:120, 110:130] = 0
        m[200, 140:450] = 0
        score, out = gap(m, ref)
        self.assertGreater(score, 0)
        self.assertEqual(out.sum(), 400)
        self.assertFalse(out[200].any())

    def test_noise_and_hidden_regions_are_reproducible(self):
        rows = np.ones((4, 10), np.float32)
        coords = np.argwhere(np.ones((2, 5)))
        state = torch.get_rng_state()
        first = train(rows, coords, 7, steps=2)
        second = train(rows, coords, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.from_numpy(rows)
        self.assertTrue(torch.equal(first(x), second(x)))

    def test_strict_calibration_and_preservation(self):
        model = Outline.__new__(Outline)
        blank = np.zeros_like(self.g, bool)
        prior = self.g > 15
        model.regions = Mock(return_value={"neural": (4, prior)})
        model.calibrate([self.g])
        self.assertFalse(model.options(self.g, blank)["neural"].any())
        model.regions.return_value = {"neural": (5, prior)}
        self.assertTrue(model.options(self.g, blank)["neural"].any())
        model.regions.reset_mock()
        self.assertIs(model.options(self.g, prior)["neural"], prior)
        model.regions.assert_not_called()

    def test_recovery_probe_counts_only_hidden_disk(self):
        model = Outline.__new__(Outline)
        model.cut = 15
        m = model.mask(self.g)
        model.center = field(m)
        model.predict = lambda hidden: [
            ("exact", m.astype("f")),
            ("empty", hidden.astype("f")),
        ]
        self.assertEqual(probe(model, [self.g] * 3), {"exact": 100, "empty": 0})
