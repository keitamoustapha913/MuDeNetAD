import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.absence import Absence, profile
from normal_parts.absence_check import compare


class AbsenceTests(unittest.TestCase):
    def setUp(self):
        self.normal = np.stack([profile(np.linspace(0.1, 0.9, 101))] * 8)

    def test_rank_profile_ignores_order_and_matches_previous_cutoff(self):
        values = np.random.default_rng(42).random(997)
        np.testing.assert_array_equal(profile(values), profile(values[::-1]))
        self.assertAlmostEqual(profile(values)[6], np.quantile(values, 0.95))

    def test_reproducibility_and_rng_isolation(self):
        before = torch.get_rng_state()
        first = Absence.fit([self.normal], 7, steps=8)
        second = Absence.fit([self.normal], 7, steps=8)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        inputs = np.stack([np.zeros(9), np.ones(9)])
        scores = first.score(inputs, self.normal)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(scores, second.score(inputs, self.normal))

    def test_uniform_loss_is_distinguishable_from_unchanged(self):
        model = Absence.fit([self.normal], 42)
        weak = self.normal[0] / (10 - 9 * self.normal[0])
        unchanged, lost = model.score([self.normal[0], weak], self.normal)
        self.assertLess(unchanged, 0)
        self.assertGreater(lost, 0)

    def test_holdout_only_fits_other_training_sets(self):
        a, b = self.normal, self.normal / 2
        groups = {"test": {"a": a[0], "b": b[0]}}
        with patch.object(Absence, "fit") as fit:
            fit.return_value.score.return_value = np.array([1.0, -1.0])
            result = compare({"a": (a, a, groups), "b": (b, b, groups), "c": None}, 7)
        self.assertEqual(len(fit.call_args_list), 3)
        for call, other in zip(fit.call_args_list[1:], [b, a], strict=True):
            self.assertEqual(len(call.args[0]), 1)
            self.assertIs(call.args[0][0], other)
        self.assertFalse(result["c"]["usable"])
        self.assertEqual(result["a"]["test"]["baseline"], ["b"])
        self.assertEqual(result["a"]["test"]["held_out"], ["a"])
        self.assertEqual(result["a"]["test"]["held_out_veto"], [])

    def test_insufficient_groups(self):
        with self.assertRaises(ValueError):
            Absence.fit([], 42)
        with self.assertRaises(ValueError):
            compare({"only": (self.normal, self.normal, {})}, 7)

    def test_visible_island_follows_overlap_and_falls_back(self):
        from normal_parts.absence import visible_mask

        field = np.zeros((8, 11), "f")
        field[:5, :5] = 0.9
        field[5:, 8:] = 0.8
        footprint = np.zeros_like(field, bool)
        footprint[4:, 4:10] = True
        np.testing.assert_array_equal(visible_mask(field, footprint), field == 0.8)
        np.testing.assert_array_equal(visible_mask(field * 0, footprint), footprint)

    def test_rejection_retains_missed_pixels_and_normal_false_alarms(self):
        from normal_parts.absence_localization import summarize

        decisions = {
            "p": {
                "g": {"baseline": ["a"], "half_odds": [], "shared": [], "held_out": []}
            }
        }
        records = {
            "p": {
                "g": {
                    "a": {"projected": [2, 8, 4], "visible": [4, 4, 4]},
                    "b": {"projected": [0, 4, 0], "visible": [0, 2, 0]},
                }
            }
        }
        scores = summarize(decisions, records)
        self.assertEqual(scores["held_out_reject"]["misses"], 1)
        self.assertEqual(scores["held_out_reject"]["foreground"], 4)
        self.assertEqual(scores["held_out_refine"]["dice"], 1)
        self.assertEqual(scores["held_out"]["good_alarms"], 1)
        self.assertAlmostEqual(scores["held_out"]["dice"], 0.8)

    def test_inference_selects_mask_without_ground_truth(self):
        net = Absence()
        vacancy = Mock(threshold=0.5, masks=[None, None])
        vacancy.samples.return_value = (None, None, np.linspace(0, 1, 21))
        row = np.zeros((3, 3))
        self.assertIsNone(net.propose(vacancy, None, row, self.normal))
        vacancy.samples.assert_not_called()
        row[0, 2] = 1
        with (
            patch("normal_parts.absence.proposals", return_value=("expected", "seen")),
            patch.object(net, "score", side_effect=[np.array([1.0]), np.array([-1.0])]),
        ):
            self.assertEqual(
                net.propose(vacancy, None, row, self.normal), ("expected", True)
            )
            self.assertEqual(
                net.propose(vacancy, None, row, self.normal), ("seen", False)
            )

    def test_adjacent_peaks_only_veto_a_visible_proposal(self):
        net = Absence()
        vacancy = Mock(threshold=0.5, masks=[None, None])
        vacancy.samples.return_value = (None, None, np.linspace(0, 1, 21))
        row = np.zeros((3, 3))
        row[0, 2] = 1
        detector = Mock(count=2)
        detector.locate.return_value = None, np.array([0.8, 0.5, 0.2])
        with (
            patch("normal_parts.absence.proposals", return_value=("expected", "seen")),
            patch.object(net, "score", side_effect=[np.array([1.0]), np.array([-1.0])]),
        ):
            self.assertEqual(
                net.propose(vacancy, None, row, self.normal, detector=detector),
                ("expected", True),
            )
            detector.locate.assert_not_called()
            self.assertIsNone(
                net.propose(vacancy, None, row, self.normal, detector=detector)
            )
            detector.locate.assert_called_once_with(None, adjacent=True)

    def test_adjacent_peaks_in_both_detector_families(self):
        from normal_parts.area_landmarks import AreaNet
        from normal_parts.landmarks import LandmarkNet

        field = torch.zeros(1, 96, 96)
        field[0, 10, 10] = 2
        field[0, 10, 12] = 1
        image = np.zeros((96, 96, 3), "uint8")
        area = AreaNet(Mock(count=2), 3)
        landmarks = LandmarkNet(torch.zeros(16), torch.ones(16), torch.ones(16), 2)
        with (
            patch.object(area, "forward", return_value=field),
            patch.object(landmarks.net, "forward", return_value=field[0, :, :, None]),
        ):
            for detector in (area, landmarks):
                self.assertEqual(detector.locate(image)[1][1], 0)
                self.assertEqual(detector.locate(image, adjacent=True)[1][1], 1)
