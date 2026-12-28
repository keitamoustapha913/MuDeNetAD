import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_color_pair as pairs


class TestColorPair(unittest.TestCase):
    def setUp(self):
        self.image = np.full((128, 128, 3), 120, "B")
        cv.circle(self.image, (66, 66), 8, (50, 60, 180), -1)
        self.empty = np.zeros(self.image.shape[:2], bool)

    def test_isolated_patch_and_disconnected_copy(self):
        row = pairs.candidates(self.image)
        peak = row[row[:, 3].argmax()]
        self.assertLessEqual(np.linalg.norm(peak[:2] - 16), 1)
        self.image[62:70, 79:82] = (50, 60, 180)
        mask = pairs.outline(self.image, peak)
        self.assertTrue(mask[66, 66])
        self.assertFalse(mask[66, 80])
        self.assertFalse(mask[0, 0])

    def test_empty_and_existing_guards(self):
        prior = ~self.empty
        for result in pairs.options(None, None, None, prior):
            self.assertIs(result, prior)
        model = (None, {42: (None, None)}, None)
        for result in pairs.options(model, 42, np.zeros_like(self.image), self.empty):
            self.assertIs(result, self.empty)

    def test_calibration_excludes_entire_photos(self):
        def samples(i):
            rows = np.full((3, 18), float(i), "f")
            return rows

        def distance(tree, rows):
            self.assertFalse(set(tree.data[:, 0]) & set(rows[:, 4]))
            return np.ones(len(rows))

        with (
            patch.object(pairs, "candidates", side_effect=samples),
            patch.object(pairs, "distance", side_effect=distance) as check,
            patch.object(pairs, "fit", return_value=lambda x: np.zeros(len(x), "f")),
        ):
            _, models, limit = pairs.learn(range(10), [10], (7,))
        self.assertEqual(check.call_count, 6)
        self.assertEqual(limit, 1)
        self.assertAlmostEqual(models[7][1], np.sqrt(0.5))

    def test_weighting_can_suppress_distance_alarm(self):
        v = pairs.candidates(self.image)
        row = v[v[:, 3].argmax()][None]
        model = (None, {7: (lambda x: np.full(len(x), -20.0, "f"), 0.5)}, 0.5)
        with (
            patch.object(pairs, "candidates", return_value=row),
            patch.object(pairs, "distance", return_value=np.ones(1)),
        ):
            raw, learned = pairs.options(model, 7, self.image, self.empty)
        self.assertTrue(raw.any())
        self.assertFalse(learned.any())

    def test_reproducibility(self):
        v = np.random.default_rng(42).normal(size=(256, 18)).astype("f")
        before = torch.get_rng_state()
        a = pairs.fit(v, 42)(v)
        b = pairs.fit(v, 42)(v)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
