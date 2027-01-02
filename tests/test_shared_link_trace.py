import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_link_trace import (
    Links,
    PathCheck,
    band,
    features,
    gaps,
    interruption,
    strip,
    trace,
)


def scene():
    y, x = np.indices((45, 71))
    p = SimpleNamespace(
        span=60.0,
        depth=10.0,
        widths=np.array([20.0, 20.0]),
        along=x - 35,
        across=y - 22,
        density=5.0,
    )
    pixels = np.zeros((33, 47, 3), "B")
    pixels[14:19, :, 1] = 200
    return p, pixels


class LinkTest(unittest.TestCase):
    def test_strip_rotates_with_pair(self):
        p, pixels = scene()
        im = np.zeros((45, 71, 3), "B")
        im[6:39, 12:59] = pixels
        im = np.repeat(np.repeat(im, 2, axis=0), 2, axis=1)
        np.testing.assert_array_equal(strip(im, p), pixels)
        p.along = np.rot90(p.along)
        p.across = np.rot90(p.across)
        np.testing.assert_array_equal(strip(np.rot90(im), p), pixels)

    def test_shift_and_boundaries(self):
        score = np.zeros((8, 13), dtype="f")
        optimal = np.r_[np.arange(8), np.arange(6, 1, -1)]
        score[optimal, np.arange(13)] = 1
        score[7, 0] = 1.5
        np.testing.assert_array_equal(trace(score), optimal)

    def test_gap_requires_two_sides(self):
        p, pixels = scene()
        pixels[:, :4] = 0
        pixels[:, 18:25] = 0
        self.assertEqual(gaps(pixels, 100), [(18, 25, 16.0, 16.0)])
        self.assertFalse(interruption(p, pixels, 100, 7, 5).any())
        mask = interruption(p, pixels, 100, 4, 5)
        self.assertTrue(mask[22, 35])
        self.assertFalse(mask[22, 15])
        self.assertFalse(mask[33, 35])
        self.assertEqual(gaps(pixels * 0, 100), [])

    def test_line_mask_stops_at_parts(self):
        p, _ = scene()
        mask = band(p, 47, np.zeros(47), 5)
        self.assertEqual(mask.sum(), 51 * 5)
        self.assertFalse(mask[:, 5].any())

    def test_texture_keeps_gray_connections(self):
        p, pixels = scene()
        white = pixels.copy()
        white[14:19] = 200

        def score(im):
            return im[:, :, 1].astype("f") / 255

        model = PathCheck([pixels, pixels], 1, score)
        self.assertIsNone(model.locate(p, pixels, 5))
        self.assertIsNone(model.locate(p, pixels * 0, 5))
        self.assertTrue(model.locate(p, white, 5).any())
        self.assertEqual(features(white).shape, (33, 47, 6))

    def test_abstain_without_pair(self):
        detector = Links.__new__(Links)
        detector.checks = {"learned_path": None}
        self.assertTrue(all(v is None for v in detector.locate(None, 1).values()))
