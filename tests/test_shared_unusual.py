import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts import shared_unusual as unusual


class UnusualTest(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((120, 160), 70.0)
        self.im = np.full((120, 160, 3), 40, "B")
        self.empty = np.zeros(self.im.shape[:2], bool)

    def test_annulus_keeps_opening(self):
        m = unusual.annulus(self.empty.shape, (40.2, 60.1), 7, 14)
        self.assertFalse(m[60, 40])
        self.assertTrue(m[60, 51])
        self.assertFalse(m[60, 55])

    def test_finds_small_bright_ring_only_inside(self):
        self.im[unusual.annulus(self.empty.shape, (40, 60), 7, 16)] = 190
        score, center, r = unusual.small_hole(self.im, self.depth, 13, 22)
        self.assertGreater(score, 80)
        np.testing.assert_allclose(center, [40, 60], atol=1)
        self.assertLessEqual(r, 8.1)
        self.assertEqual(unusual.small_hole(self.im, self.depth * 0, 13, 22)[0], 0)

    def test_angular_frequency_survives_rotation(self):
        wave = 120 + 50 * np.cos(11 * np.arange(128) * 2 * np.pi / 128)
        fields = np.broadcast_to(wave, (2, 33, 128))
        a = unusual.angular(fields, 13, 22)
        self.assertEqual(a[0].argmax() + 6, 11)
        np.testing.assert_allclose(
            a, unusual.angular(np.roll(fields, 15, 2), 13, 22), atol=0.001
        )

    def test_normal_shaft_probability_suppresses_glint(self):
        shade = SimpleNamespace(width=33, depth=self.depth, ref=None)
        residue = SimpleNamespace(net=None)
        xy = np.c_[np.arange(20, 100), np.full(80, 60)]
        maps = np.zeros((1, 3, 30, 40))
        with (
            patch.object(unusual.color, "groups", return_value=[(80, 100, xy)]),
            patch.object(unusual.dense, "predict_maps", return_value=maps),
        ):
            self.assertEqual(unusual.slender(self.im, shade, residue)[0], 0)
            maps[0, 0] = 1
            self.assertGreater(unusual.slender(self.im, shade, residue)[0], 0)

    def test_preserves_prior_and_abstains_without_support(self):
        self.assertIsNone(unusual.Unusual.learn(None, None, [], []))
        model = unusual.Unusual(None, None, 13, 22, 10, np.ones(20), 20, 0)
        self.empty[1, 2] = True
        self.assertIs(model.options(self.im, self.empty)["complete"], self.empty)

    def test_controls_are_independent(self):
        shade = SimpleNamespace(width=33, depth=self.depth)
        res = SimpleNamespace(model=SimpleNamespace(model=None))
        model = unusual.Unusual(shade, res, 13, 22, 10, np.ones(20), 20, 0)
        xy = cv.boxPoints(((110, 60), (50, 7), 20)).astype("i")
        with (
            patch.object(unusual, "small_hole", return_value=(22, (40, 60), 7)),
            patch.object(unusual, "locate", return_value=None),
            patch.object(unusual, "slender", return_value=(24, xy)),
        ):
            masks = model.options(self.im, self.empty)
        self.assertFalse((masks["small"] & masks["thin"]).any())
        self.assertFalse(masks["periodic"].any())
        np.testing.assert_array_equal(masks["small"] | masks["thin"], masks["complete"])
