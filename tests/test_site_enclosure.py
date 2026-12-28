import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.site_enclosure import (
    Enclosure,
    bins,
    bounds,
    enclosure,
    ends,
    frame,
    occupied,
    surprise,
)


class EnclosureTests(unittest.TestCase):
    def test_mobile_gate(self):
        self.assertIsNone(Enclosure.learn(None, None, None, None, 7))
        self.assertIsNone(Enclosure.learn(object(), None, None, None, 7))

    def test_no_delineated_frame(self):
        im = np.zeros((80, 100, 3), np.uint8)
        self.assertIsNone(frame(im))
        model = Enclosure()
        model.span = None
        model.inv = SimpleNamespace(pop=None)
        prior = np.ones(im.shape[:2], bool)
        results = model.review(im, prior, None, None, None)
        self.assertEqual(len(results), len(model.names))
        self.assertTrue(all(v is prior for v in results))

    def test_margin_follows_placement(self):
        im = np.zeros((150, 220, 3), np.uint8)
        im[20:125, 10:190] = 100
        geometry = frame(im)
        origin, axes, size = geometry
        centers = origin + np.array([[12, 15], [120, 90]]) @ axes
        margin = bounds([geometry], [centers], 6)
        self.assertGreater(margin[1, 0], 40)
        self.assertEqual(margin[1, 1], 0)
        mask = enclosure(im.shape[:2], geometry, margin)
        self.assertTrue(mask[75, 100])
        self.assertFalse(mask[75, 175])
        moved = enclosure(im.shape[:2], (origin + [8, 5], axes, size), margin)
        np.testing.assert_array_equal(moved, np.roll(mask, (5, 8), axis=(0, 1)))
        self.assertIsNone(enclosure(im.shape[:2], geometry, np.ones((2, 2)) * 200))

    def test_exclude_supported_centers(self):
        pop = SimpleNamespace(count=2, cutoff=4, radius=4)
        span = SimpleNamespace(weak=1, limits=([10, 20],))
        mask = occupied((80, 80), pop, [(5, 20, 20), (3, 50, 50)], ([], [], []), span)
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[50, 50])

    def test_local_color_change(self):
        im = np.full((40, 60, 3), 80, np.uint8)
        hist = np.bincount(bins(im).ravel(), minlength=32768)
        im[10:30, 15:35, 1] = 255
        response = surprise(im, hist)
        self.assertEqual(response[2, 2], 0)
        self.assertGreater(response[20, 24], 4)

    def test_explained_texture_does_not_trigger_tips(self):
        im = np.zeros((100, 160, 3), np.uint8)
        im[40:60, 25:135:2] = 255
        region = np.ones(im.shape[:2], bool)
        self.assertFalse(ends(im, region, region, 16).any())
        self.assertTrue(ends(im, ~region, region, 16).any())
