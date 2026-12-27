import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.site_glyph import Inspector, Reference, glyph_loc, inputs
from normal_parts.site_glyph_results import fill


class TestFineDetail(unittest.TestCase):
    def test_constant_scene_abstains(self):
        im = np.zeros((150, 150, 3), "uint8")
        self.assertIsNone(Reference.learn([im] * 6, [im]))

    def test_translation_recovered(self):
        rng = np.random.default_rng(42)
        k = rng.integers(0, 255, (25, 41), "uint8")
        im = np.zeros((200, 200), "uint8")
        im[102:127, 46:87] = k
        score, aligned, m = glyph_loc(im, k, np.array([90, 90]))
        self.assertGreater(score, 0.99)
        np.testing.assert_allclose(m[:, 2], [46, 102], atol=0.2)
        self.assertLess(cv.absdiff(k, aligned).mean(), 2)

    def test_ignore_one_pixel_shift(self):
        k = np.zeros((21, 21), "uint8")
        k[9, 9] = 128
        self.assertEqual(inputs(k, np.roll(k, 1, 1))[9, 9, 3], 0)
        self.assertEqual(inputs(k, np.zeros_like(k))[9, 9, 3], 1)

    def test_preserve_nonempty_masks(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(Inspector.refine(Mock(), None, prior, 42), prior)

    def test_no_truth_available_to_decide(self):
        opts = {"42": {"a": [0, 0, 9], "b": [10, 2, 7]}}
        opts["uncapped42"] = opts["42"].copy()
        old = {"a": [0, 0, 0], "b": [10, 1, 4]}
        self.assertEqual(fill(old, opts, "42"), {"a": [0, 0, 9], "b": [10, 1, 4]})
        opts["uncapped42"]["a"] = [0, 0, 4]
        with self.assertRaises(ValueError):
            fill(old, opts, "42")
