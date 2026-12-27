import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from normal_parts.site_template import align, fields, select, signal, slot
from normal_parts.site_template_results import apply


class TemplateTest(unittest.TestCase):
    def test_alignment_tracks_translation(self):
        image = np.zeros((100, 90, 3), np.uint8)
        image[20:70, 20:48, 1] = 200
        image[50:66, 48:73, 1] = 160
        shifted = np.roll(image, (4, -3), (0, 1))
        corrected, mat = align(signal(image, 1), shifted, 1)
        np.testing.assert_allclose(mat[:, 2], [-3, 4], atol=0.25)
        self.assertLess(cv.absdiff(corrected, image).mean(), 1)
        self.assertIsNone(align(signal(image, 1), np.zeros_like(image), 1))

    def test_single_lost_section(self):
        model = SimpleNamespace(heights=[60], pairs=[np.zeros((3, 2))])
        center = np.zeros((90, 90, 3), "f")
        center[15:75, 25:72, 0] = 220
        patch = center.copy()
        patch[35:55] = 0
        f = fields(patch, center, np.full_like(center, 12))
        mask, first, second = slot(model, 0, center, f)
        self.assertTrue(mask[45, 50])
        self.assertFalse(mask[25, 50])
        self.assertGreater(first - second, 0.33)

    def test_pick_extent(self):
        self.assertEqual(select([2, 0.8, 2, 0.7, 0.5], 200, 100), 7)
        self.assertEqual(select([2, 0.8, 2, 0.7, 0.1], 20, 100), 4)
        self.assertEqual(select([2, 0.8, 2, 0.2, 0.1], 20, 100), 1)
        self.assertIsNone(select([2, 0.8, 0.5, 0.2, 0.1], 70, 100))
        self.assertIsNone(select([1, 0.8, 2, 0.7, 0.1], 20, 100))
        self.assertIsNone(select([2, 1.3, 1, 0.2, 0.1], 0, 100))

    def test_replay_never_uses_overlap_for_selection(self):
        d = {"x": {"a": [10, 0, 0], "b": [10, 0, 0]}}
        opts = [[1.5, 0.4, 0.5, 0.2, 0.1], [0, 20]]
        data = {"x": {"42": [50, {"a": [*opts, [0, 10]], "b": [*opts, [10, 10]]}]}}
        out = apply(d, data, "42")
        self.assertEqual(out["x"], {"a": [10, 0, 10], "b": [10, 10, 10]})
        self.assertEqual(d["x"]["a"], [10, 0, 0])
