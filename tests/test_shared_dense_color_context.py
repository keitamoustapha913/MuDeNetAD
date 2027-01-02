import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_dense_color_context as context


class ColorContextTests(unittest.TestCase):
    def setUp(self):
        self.old = np.zeros((30, 80), bool)
        self.old[5:7, 3:6] = True
        self.old[5:7, 15:18] = True
        self.old[5:7, 60:63] = True
        self.scores = np.zeros(self.old.sum())
        self.scores[0] = 4

    def test_strict_limit_preserves_every_warning(self):
        for result in context.select(self.old, self.scores, 4):
            np.testing.assert_array_equal(result, self.old)

    def test_keep_whole_components_and_only_nearby_fragments(self):
        peak, nearby = context.select(self.old, self.scores, 3)
        self.assertEqual(peak.sum(), 6)
        self.assertEqual(nearby.sum(), 12)
        self.assertTrue(nearby[6, 17])
        self.assertFalse(nearby[:, 60:].any())
        self.assertFalse((nearby & ~self.old).any())
        self.assertEqual(self.old.sum(), 18)

    def test_multiple_strong_fragments(self):
        self.scores[-1] = 4
        peak, nearby = context.select(self.old, self.scores, 3)
        self.assertEqual(peak.sum(), 12)
        np.testing.assert_array_equal(nearby, self.old)

    def test_blank_or_single_warning_skips_image_read(self):
        with patch.object(context, "read", side_effect=AssertionError):
            for old in (np.zeros_like(self.old), self.old[:, :10]):
                for result in context.review(None, old, None, 0):
                    np.testing.assert_array_equal(result, old)

    def test_local_color_and_spread(self):
        image = np.full((32, 32, 3), (30, 60, 90), dtype="B")
        np.testing.assert_allclose(context.local(image)[10, 10], [60 / 128, 0, -6, 0])

    def test_calibration_takes_largest_reference_score(self):
        images = [np.full((16, 16, 3), v, "B") for v in (64, 128, 32)]
        self.assertEqual(context.calibrate(images, lambda x: x[..., 0]), 1)

    def test_retraining_is_deterministic_and_preserves_rng(self):
        image = np.random.default_rng(42).integers(256, size=(32, 32, 3), dtype="B")
        state = torch.get_rng_state()
        x = torch.tensor(context.local(image))
        a = context.train([image], 7)(x)
        b = context.train([image], 7)(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.equal(a, b))

    def test_repeated_footprints_survive_even_when_rotated(self):
        old = np.zeros_like(self.old)
        old[1:6, 1:11] = True
        old[5:15, 40:45] = True
        nearby = old.copy()
        nearby[:, 40:] = False
        np.testing.assert_array_equal(context.preserve_repeats(old, nearby), old)

    def test_different_footprints_and_specks_allow_review(self):
        old = np.zeros_like(self.old)
        old[1:6, 1:11] = True
        old[5:25, 40:45] = True
        old[15, 60:65:2] = True
        nearby = old.copy()
        nearby[:, 40:] = False
        np.testing.assert_array_equal(context.preserve_repeats(old, nearby), nearby)

    def test_equal_boxes_can_enclose_unrelated_shapes(self):
        old = np.zeros_like(self.old)
        old[2:14, 2:14] = True
        old[2:14, 40] = True
        old[2, 40:52] = True
        nearby = old.copy()
        nearby[:, 40:] = False
        np.testing.assert_array_equal(context.preserve_repeats(old, nearby), old)
        np.testing.assert_array_equal(context.preserve_shapes(old, nearby), nearby)

    def test_rotated_repeated_mask_preserves_the_group(self):
        old = np.zeros_like(self.old)
        mask = np.ones((5, 12), bool)
        mask[:2, :4] = False
        old[2:7, 2:14] = mask
        old[2:14, 40:45] = np.rot90(mask, -1)
        nearby = old.copy()
        nearby[:, 40:] = False
        np.testing.assert_array_equal(context.preserve_shapes(old, nearby), old)

    def test_centered_intersection_penalizes_unmatched_area(self):
        a = np.ones((6, 8), bool)
        b = np.ones((6, 4), bool)
        self.assertEqual(context.centered_iou(a, b), 0.5)
        self.assertEqual(context.centered_iou(b, a), 0.5)
