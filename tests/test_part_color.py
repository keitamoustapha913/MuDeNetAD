import unittest

import numpy as np
import torch

from normal_parts.part_color import PartColor, sample_colors
from normal_parts.part_color_check import summarize


class PartColorTests(unittest.TestCase):
    def test_only_pixels_in_region_are_sampled(self):
        image = np.zeros((8, 8, 3), "uint8")
        image[1, 2] = 255
        mask = image[:, :, 0] > 0
        self.assertTrue(np.all(sample_colors(image, mask, 7) == 1))
        with self.assertRaises(ValueError):
            sample_colors(image, ~np.ones_like(mask), 7)

    def test_training_is_repeatable_and_embedding_ignores_order(self):
        pixels = np.random.default_rng(42).random((8, 128, 3), dtype="f")
        before = torch.get_rng_state()
        model = PartColor.fit(pixels, 7, steps=4)
        repeat = PartColor.fit(pixels, 7, steps=4)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        actual = model.embed(pixels)
        torch.testing.assert_close(actual, repeat.embed(pixels))
        torch.testing.assert_close(actual, model.embed(pixels[:, ::-1].copy()))
        scores = model.scores(pixels, actual)
        np.testing.assert_array_equal(scores[:, 1], 0)

    def test_empty_predictions_still_count_and_missing_parts_keep_their_mask(self):
        decisions = {"p": {"g": {"held_out": ["a"], "baseline": ["a"]}}}
        pair = {"projected": [2, 4, 4], "visible": [4, 4, 4]}
        archive = {
            "decisions": decisions,
            "counts": {"p": {"g": {"a": pair, "b": pair}}},
        }
        votes = {"g/a": [False] * 4, "g/b": [False, True, False, True]}
        report = {
            "decisions": decisions,
            "evidence": {"p": {"visible": votes, "projected": votes}},
        }
        scores = summarize(report, archive)
        self.assertEqual(scores["visible_classifier"]["misses"], 1)
        self.assertEqual(scores["visible_classifier"]["foreground"], 8)
        self.assertEqual(scores["visible_classifier"]["hits"], 2)
        self.assertEqual(scores["visible_embedding"]["hits"], 6)
        self.assertEqual(scores["selected_classifier"]["hits"], 0)
        with self.assertRaises(ValueError):
            summarize(report, {"decisions": {}})
