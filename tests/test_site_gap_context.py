import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_gap_context as context


class GapContextTest(unittest.TestCase):
    def test_learns_which_color_surrounds_the_item(self):
        y, x = np.indices((64, 64))
        inside = np.hypot(y - 32, x - 32) < 14
        cell = np.ones_like(inside)
        for a, b in [(20, 200), (200, 20)]:
            image = np.full((64, 64, 3), b, "B")
            image[inside] = a
            with patch.object(context.depth.interior, "centers", return_value=[(32, 32, 1)]):
                model = context.learn([image], cell, 1, 14)
            part = cell.copy()
            part[:8] = False
            mask = context.surface(image, part, model)
            self.assertTrue(mask[16, 8])
            self.assertFalse(mask[32, 32])
            self.assertFalse(mask[:8].any())

    def test_does_not_infer_a_surface_without_training_examples(self):
        image = np.zeros((64, 64, 3), "B")
        cell = np.ones((64, 64), bool)
        with patch.object(context.depth.interior, "centers", return_value=None):
            self.assertIsNone(context.learn([image], cell, 2, 10))
        with patch.object(context.depth.interior, "centers", return_value=[(32, 32, 1)]):
            self.assertIsNone(context.learn([image], cell, 1, 60))

    def test_calibrates_channels_independently_on_both_normal_splits(self):
        def maps(scores, **kwargs):
            return np.array(scores)[None, None, :], np.ones((1, 1), bool)

        images = [[(4, 3, 5)], [(2, 6, 1)], [(4, 5, 6), (5, 7, 5)]]
        with patch.object(context, "responses", side_effect=maps):
            regions = list(context.proposals(images, ()))
        self.assertEqual([(i, j) for i, j, _ in regions], [(0, 2), (1, 0), (1, 1)])

    def test_no_layout_leaves_all_images_alone(self):
        with patch.object(context.depth, "layout", return_value=None):
            self.assertEqual(context.review([[], [], []], None), {})

    def test_select_preserves_each_network_independently(self):
        changes = {(2, 0): "ridge", (2, 2): "second", (3, 1): "first"}
        self.assertEqual(
            context.select(changes, "neural"), {(2, 1): "second", (3, 0): "first"}
        )
        self.assertEqual(
            context.select(changes, "ridge"), {(2, 0): "ridge", (2, 1): "ridge"}
        )

    def test_agreement_requires_overlapping_regions_in_the_same_photo(self):
        ridge = np.array([True, True, False])
        changes = {
            (0, 0): ridge,
            (0, 1): np.array([True, False, False]),
            (0, 2): np.array([False, False, True]),
            (1, 1): ridge,
            (2, 0): ridge,
        }
        chosen = context.select(changes, "agreement")
        self.assertEqual(list(chosen), [(0, 0)])
        self.assertIs(chosen[0, 0], ridge)
