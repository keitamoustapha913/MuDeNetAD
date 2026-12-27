import unittest

import numpy as np
import torch

from normal_parts.flank import accept, features, learn, limits, nick, proposal
from normal_parts.flank_results import coverage, replay


class FlankTests(unittest.TestCase):
    def test_constant_surface_has_neutral_details(self):
        im = np.full((17, 21, 3), 45, "uint8")
        feat = features(im)
        np.testing.assert_array_equal(feat[:, :, :3], im)
        self.assertTrue((feat[:, :, 3:] == 128).all())

    def test_one_connected_region(self):
        class Model:
            def raw(self, x):
                return np.float32([[4, 4, -1, -1], [-1, -1, -1, 6]])

        stats, mask = proposal(Model(), np.zeros((4, 8, 3), "uint8"))
        self.assertEqual(stats, [8, 4, 6])
        self.assertEqual(mask.sum(), 8)
        self.assertFalse(mask[:, 4:].any())

    def test_calibration(self):
        cutoff = limits([[8, 1, 3], [7, 2, 4]])
        self.assertFalse(accept([8, 3, 7], cutoff, 0))
        self.assertTrue(accept([9, 1, 3], cutoff, 0))
        self.assertFalse(accept([9, 1, 3], cutoff, 0, "confidence"))
        self.assertFalse(accept([9, 3, 4], cutoff, 0, "both"))
        with self.assertRaises(ValueError):
            limits([])

    def test_no_truth_or_split_based_selection(self):
        rows = {
            "a": {"good/0": [0, 0, 0], "damage/1": [8, 0, 0], "damage/2": [8, 0, 5]}
        }
        data = {
            "a": {
                "cal": [[4, 2, 3]],
                "images": {
                    k: [t, min(2, t), 4, [6, 3, 4]]
                    for k, (t, _, _) in rows["a"].items()
                },
            }
        }
        out = replay(rows, data)["a"]
        self.assertEqual([v[2] for v in out.values()], [4, 4, 5])
        self.assertEqual(rows["a"]["good/0"][2], 0)
        data["a"]["images"]["damage/1"][0] = 7
        with self.assertRaises(ValueError):
            replay(rows, data)

    def test_training_repeat_and_rng(self):
        crops = np.full((3, 64, 64, 3), 120, "uint8")
        state = torch.get_rng_state()
        preds = [learn(crops, 7, steps=1).raw(features(crops[0])) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(*preds)

    def test_short_marks_preserve_clean_pixels(self):
        im = np.full((64, 64, 3), 120, "uint8")
        changed, mask = nick(im, np.random.default_rng(42))
        self.assertGreater(mask.max(), 0.5)
        np.testing.assert_array_equal(changed[mask == 0], im[mask == 0])
        self.assertTrue((changed != im).any())

    def test_possible_recoveries_ignore_existing_masks(self):
        rows = {"a": [10, 0, 0], "b": [10, 0, 5], "c": [0, 0, 0]}
        records = {
            "images": {"a": [10, 5, 10, []], "b": [10, 10, 10, []], "c": [0, 0, 1, []]}
        }
        stats = coverage(rows, records)
        self.assertEqual(stats["possible_recoveries"], 1)
        self.assertEqual(stats["mean_dice"], 50)
        self.assertEqual(stats["good_proposals"], 1)
