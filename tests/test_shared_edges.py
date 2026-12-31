import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_edges as shared
from normal_parts.shared_edge_transfer import measure
from normal_parts.shared_edges_results import compare, validate


class SharedEdgesTests(unittest.TestCase):
    def setUp(self):
        self.limits = np.array([[[3.0, 4.0], [1.0, 2.0]], [[2.0, 4.0], [1.0, 2.0]]])
        self.options = [[0, 0, 4.0, [[2, 2], [3, 4]]], [0, 1, 6.0, [[3, 3], [4, 5]]]]
        self.base = {"item": (6, [[0, 0]])}
        self.run = {
            "limits": self.limits.tolist(),
            "images": {"item": [6, self.options]},
        }

    def test_exclusion_removes_all_target_regions(self):
        groups = {"x": [1, 2], "y": [3], "z": [4]}
        with patch.object(shared, "pooled", side_effect=lambda x: x):
            self.assertEqual(shared.exclude(groups, "x"), [3, 4])
            with self.assertRaises(ValueError):
                shared.exclude({"x": [1]}, "x")

    def test_every_fifth_photo_is_held_out_before_discovery(self):
        from pathlib import Path

        train = np.broadcast_to(np.arange(12)[:, None, None, None], (12, 96, 96, 3))
        with (
            patch.object(shared, "load_normals", return_value=train),
            patch.object(shared.change_regions, "stable", return_value=[]) as stable,
        ):
            shared.training_sets([Path("example")])
        self.assertEqual(
            stable.call_args.args[0][:, 0, 0, 0].tolist(), [1, 2, 3, 4, 6, 7, 8, 9, 11]
        )

    def test_compare_paired_pixels_with_fixed_weights(self):
        pair = torch.tensor([[-2.0], [1.0]]), torch.tensor([[2.0], [0.0]])
        self.assertEqual(measure((torch.nn.Identity(), 0.0, 1.0), pair), [2, 1, 1, 1])

    def test_normalized_peak_and_tie(self):
        self.assertEqual(
            shared.decision(self.limits, self.options, "validation"), [3, 4]
        )
        self.assertEqual(shared.decision(self.limits, self.options, "both"), [4, 5])
        self.assertIsNone(shared.decision(self.limits, self.options, "stable"))

    def test_two_scales_must_refer_to_same_region(self):
        self.options[1][0] = 1
        self.assertIsNone(shared.decision(self.limits, self.options, "scales"))

    def test_existing_mask_is_never_replaced(self):
        runs = {"42": self.run, "7": self.run}
        base = {"item": (6, [[1, 4]])}
        self.assertTrue(all(x == [1, 4] for x in compare(base, runs, 42)["item"][1]))
        self.assertEqual(
            compare(base, runs, 42, standalone=True)["item"][1][-1], [4, 5]
        )

    def test_invalid_overlap_and_duplicates_fail(self):
        self.options.append(self.options[0])
        with self.assertRaisesRegex(ValueError, "proposal"):
            validate(self.base, self.run)
        self.options.pop()
        self.options[0][3][1] = [1, 5]
        with self.assertRaisesRegex(ValueError, "nested"):
            validate(self.base, self.run)

    def test_sampling_matches_and_repeats(self):
        images = np.full((2, 96, 96, 3), 80, "uint8")
        mask = np.ones((96, 96), bool)
        x, y = shared.sample(images, mask, amount=3)
        self.assertEqual(x.shape, y.shape)
        self.assertFalse(torch.equal(x, y))
        torch.testing.assert_close(y, shared.sample(images, mask, amount=3)[1])

    def test_threshold_obeys_ties_and_rejects_bad_data(self):
        from normal_parts.shared_edge_calibration import threshold

        clean = torch.tensor([1.0, 2.0, 3.0])
        changed = torch.tensor([2.0, 2.0, 5.0])
        self.assertEqual(threshold((clean, changed)), 1.0)
        with self.assertRaises(ValueError):
            threshold((clean, changed[1:]))
        with self.assertRaises(ValueError):
            threshold((clean, changed * float("nan")))

    def test_shifted_scores_calibrated_without_changing_classifier(self):
        from normal_parts.shared_edge_calibration import report

        calibration = torch.tensor([[10.0], [11.0]]), torch.tensor([[12.0], [13.0]])
        test = torch.tensor([[8.0], [9.0]]), torch.tensor([[14.0], [15.0]])
        r = report((torch.nn.Identity(), 0.0, 1.0), calibration, test)
        self.assertEqual(r["zero"], [0, 2])
        self.assertEqual(r["calibrated"], [2, 2])
        self.assertEqual(r["limit"], 11.0)

    def test_live_rule_requires_both_runs_and_keeps_nonempty_input(self):
        models = {"42": object(), "7": object()}
        limits = {s: self.limits for s in models}
        with (
            patch.object(shared, "calibrate", return_value=limits),
            patch.object(shared, "fields") as maps,
            patch.object(shared, "candidates", side_effect=[self.options, []]),
        ):
            maps.return_value = {s: None for s in models}
            predict = shared.inspector(None, [1], models, 42, "agreement")
            prior = np.ones((5, 5), bool)
            self.assertIs(predict(None, prior), prior)
            maps.assert_not_called()
            empty = ~prior
            self.assertIs(predict(None, empty), empty)

    def test_live_outline_matches_replay_after_both_models_vote(self):
        m = np.ones((3, 4), bool)
        options = [(0, j, 9.0, [m, m]) for j in (0, 1)]
        selected = shared.select(
            {s: self.limits for s in ("42", "7")},
            {s: options for s in ("42", "7")},
            42,
            "agreement",
        )
        self.assertIs(selected, m)

    def test_synthetic_audit_detects_changed_control(self):
        from normal_parts.shared_edge_calibration import verify

        runs = {s: {"held": [10, 7, 5, 8]} for s in ("42", "7")}
        transfer = {"one": [{"runs": runs}]}
        report = {
            "one": [
                {
                    s: {"count": 10, "zero": [7, 5], "calibrated": [8, 8], "limit": 1.0}
                    for s in runs
                }
            ]
        }
        self.assertEqual(next(verify(transfer, report))[-2:], (60.0, 80.0))
        report["one"][0]["42"]["zero"] = [6, 5]
        with self.assertRaisesRegex(ValueError, "control"):
            list(verify(transfer, report))

    def test_ceiling_uses_only_one_candidate_per_image(self):
        from normal_parts.shared_edge_coverage import coverage

        truth = np.ones(6, bool)
        first = np.arange(6) < 2
        self.assertEqual(coverage([first, ~first], truth), [6, 4])
        self.assertEqual(coverage([], truth), [6, 0])
        with self.assertRaises(ValueError):
            coverage([first], ~truth)

    def test_matched_region_does_not_increase_area(self):
        from normal_parts.rare_surface import matched_area

        field = np.array([[0.0, 5.0], [0.0, 5.0]], dtype="f")
        mask = matched_area(field, (4, 4), 5)
        self.assertEqual(mask.sum(), 5)
        self.assertTrue(mask[:, 3].all())
        with self.assertRaises(ValueError):
            matched_area(field, (4, 4), 17)

    def test_repeated_excursion_outweighs_isolated_noise(self):
        from normal_parts.rare_surface import excursion

        images = np.zeros((100, 2, 2, 3), "B")
        images[:10, 0, 1] = 100
        images[0, 1, 1] = 255
        strength = excursion(images)
        self.assertEqual(strength[0, 1], 100.0)
        self.assertEqual(strength[1, 1], 0.0)
