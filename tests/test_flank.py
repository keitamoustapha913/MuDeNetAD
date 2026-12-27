import unittest

import numpy as np
import torch

from normal_parts.flank import accept, features, learn, limits, nick, proposal
from normal_parts.flank_results import coverage, replay, structural_bound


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

    def test_gain_bound_averages_over_all_damaged_photos(self):
        rows = {
            "n": {
                "structural_anomalies/1": [10, 0, 0],
                "structural_anomalies/2": [20, 0, 3],
                "logical_anomalies/3": [10, 0, 0],
            }
        }
        data = {"n": {"images": {"structural_anomalies/1": [10, 5, 10, []]}}}
        self.assertEqual(structural_bound(rows, data), (1, 1, 25))


class PairTests(unittest.TestCase):
    def test_suppress_recurring_peaks(self):
        from normal_parts.flank_pair import Adjusted

        class Model:
            def raw(self, x):
                return np.float32([[2, -2], [-1, 1]])

        im = np.ones((4, 4, 3), "uint8")
        model = Adjusted(Model(), [im, im])
        self.assertEqual(model.raw(features(im)).max(), 0)

    def test_agreement_requires_overlap_and_both_limits(self):
        from normal_parts.flank_pair import accepts

        self.assertFalse(accepts([1.5, 1.3], 0, 0))
        self.assertFalse(accepts([1.5, 1.3], 3, 1))
        self.assertFalse(accepts([1.5, 1], 3, 0))
        self.assertTrue(accepts([1.5, 1.01], 3, 0))
        self.assertTrue(accepts([1.5, 0.9], 3, 0, "geometric"))

    def test_replay_checks_eligibility(self):
        from normal_parts.flank_pair_results import replay

        rows = {"a": {"a": [10, 0, 0], "b": [10, 3, 7]}}
        entry = [10, [1.1, 1.2], [[8, 10], [4, 5]]]
        data = {"a": {"images": {"a": entry, "b": entry}}}
        self.assertEqual(replay(rows, data)["a"], {"a": [10, 8, 10], "b": [10, 3, 7]})
        self.assertEqual(replay(rows, data, common=True)["a"]["a"], [10, 4, 5])
        del data["a"]["images"]["a"]
        with self.assertRaises(ValueError):
            replay(rows, data)

    def test_inference_preserves_prior_and_unions_overlapping_regions(self):
        from normal_parts.flank_pair import predict

        class Net:
            def __init__(self, x):
                self.x = x

            def raw(self, x):
                return np.float32([self.x, [-1, -1, -1]])

        models = [Net([2, 2, -1]), Net([-1, 2, 2])]
        im = np.ones((4, 6, 3), "uint8")
        prior = np.zeros((4, 6), bool)
        self.assertEqual(predict(models, [[3], [3]], im, prior).sum(), 12)
        self.assertFalse(predict(models, [[4], [3]], im, prior).any())
        prior[3, 3] = True
        self.assertIs(predict([], [], im, prior), prior)
