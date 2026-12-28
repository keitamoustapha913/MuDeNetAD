import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_patch_memory import (
    PatchMemory,
    centered,
    features,
    project,
    refine,
)


class PatchMemoryTest(unittest.TestCase):
    def test_texture_distinguishes_equal_average_color(self):
        image = np.full((31, 31, 3), 120, np.uint8)
        pattern = image.copy()
        pattern[::2] += 40
        pattern[1::2] -= 40
        flat = features(image, 10)[15, 15]
        rough = features(pattern, 10)[15, 15]
        np.testing.assert_array_equal(flat[:3], rough[:3])
        self.assertGreater(rough[3], flat[3])
        self.assertGreater(rough[6], flat[6])

    def test_sample_position_survives_projection_and_cropping(self):
        field = np.zeros((4, 5))
        field[2, 3] = 1
        mask = project(field, (17, 23), 0.99)
        self.assertEqual(mask.shape, (17, 23))
        self.assertEqual(np.argwhere(mask).tolist(), [[10, 15]])

    def test_part_must_be_near_peak_and_have_a_normal_length(self):
        rows = np.array([[60, 10, 30, 30], [90, 10, 10, 10]])
        sizes = np.array([60, 120])
        self.assertTrue(centered(rows, [30, 33], sizes, 5))
        self.assertFalse(centered(rows, [10, 10], sizes, 5))
        self.assertFalse(centered(rows[:0], [10, 10], sizes, 5))

    def test_only_one_smaller_overlapping_patch_can_replace_alarm(self):
        prior = np.zeros((50, 50), bool)
        prior[:20] = True
        mask = np.zeros_like(prior)
        mask[5:15, 5:15] = True
        self.assertIs(refine(prior, mask), mask)
        mask[30, 30] = True
        self.assertIs(refine(prior, mask), prior)
        self.assertIs(refine(prior, ~prior), prior)
        self.assertIs(refine(prior, prior.copy()), prior)

    def test_calibration_and_empty_warning(self):
        span = SimpleNamespace(
            dense=(None, None, None, 10), limits=(np.array([60, 90]),)
        )
        image = np.zeros((51, 53, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        model = PatchMemory.learn(span, [image], [image], 42)
        self.assertIs(model.predict(image, prior), prior)
        image[10:30, 10:30] = 255
        with patch(
            "normal_parts.site_patch_memory.proposals", return_value=np.empty((0, 5))
        ):
            self.assertIs(model.predict(image, prior), prior)
        with patch(
            "normal_parts.site_patch_memory.proposals",
            return_value=np.array([[60, 10, 20, 20]]),
        ):
            self.assertTrue(model.predict(image, prior)[20, 20])
