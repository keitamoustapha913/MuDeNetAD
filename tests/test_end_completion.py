import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.dice_margin import sensitivity
from normal_parts.end_completion import EndCompletion, align, targets, visible
from normal_parts.zone_chip import ZoneChip


class TestEndCompletion(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((20, 41, 61), dtype="f")
        self.rows[:, 15:26, 11:51] = 1
        self.rows[:, 7:34, 43:51] = 1
        self.rows[:, 9:32, 11:16] = 1

    def test_alignment_and_hidden_region(self):
        aligned, edge = align(self.rows)
        np.testing.assert_array_equal(edge, 50)
        moved, edge = align(np.roll(self.rows, -3, axis=2))
        np.testing.assert_array_equal(edge, 47)
        np.testing.assert_array_equal(moved, aligned)
        narrow = aligned.copy()
        narrow[:, :, 40:] = 0
        np.testing.assert_array_equal(visible(aligned), visible(narrow))
        self.assertTrue(targets(aligned).any())
        self.assertFalse(targets(narrow).any())

    def test_registration_and_fallback(self):
        model = EndCompletion(Mock(), targets(self.rows)[0].astype("f"), 40)
        matrix = np.eye(2, 3, dtype="f")
        initial = matrix.copy()
        for delta in (-4, 0, 3):
            values = np.roll(self.rows[0], delta, axis=1)
            mask = model.project(values, matrix, values.shape, average=True)
            expected = np.zeros_like(values, bool)
            expected[7:34, 43 + delta : 51 + delta] = True
            np.testing.assert_array_equal(mask, expected)
        np.testing.assert_array_equal(matrix, initial)
        self.assertIsNone(model.project(np.zeros_like(values), matrix, values.shape))

    def test_fit_does_not_change_rng(self):
        state = torch.get_rng_state()
        model = EndCompletion.fit(self.rows, 7, steps=3)
        torch.testing.assert_close(torch.get_rng_state(), state)
        self.assertEqual(model.samples, 40)
        self.assertEqual(model.predict(self.rows).shape, (20, 41, 21))
        self.assertIsNone(EndCompletion.fit(self.rows[:2], 7))

    def test_original_alarm_is_required(self):
        chip = ZoneChip()
        chip.net = chip.model = Mock()
        chip.limit = 1
        chip.completion = Mock()
        with patch("normal_parts.zone_chip.response", return_value=(1, None)):
            self.assertIsNone(chip.predict(np.zeros((40, 60, 3), "uint8")))
        chip.completion.project.assert_not_called()


class TestMargin(unittest.TestCase):
    def test_strict_cut_and_strata(self):
        rows = {
            "good/0": [0, 1, 0],
            "logical_anomalies/0": [0, 50, 50],
            "structural_anomalies/0": [8, 9, 10],
            "structural_anomalies/1": [4, 4, 4],
        }
        report = sensitivity(rows, "structural_anomalies", 0.8)
        self.assertEqual(report["extra_false_pixels_to_fail"], 2)
        self.assertEqual(report["single_omissions_to_fail"], ["structural_anomalies/1"])
        self.assertEqual(report["clean_false_pixels"], 1)
        self.assertEqual(
            sensitivity(rows, "combined", 0.8)["extra_false_pixels_to_fail"], 0
        )

    def test_fractional_margin_and_undefined_omission(self):
        report = sensitivity(
            {"structural_anomalies/a": [1, 1, 1]}, "structural_anomalies", 0.85
        )
        self.assertEqual(report["extra_false_pixels_to_fail"], 1)
        self.assertEqual(report["single_omissions_to_fail"], [])

    def test_exact_threshold_is_a_failure(self):
        counts = {"structural_anomalies/x": [17, 20, 20]}
        report = sensitivity(counts, "structural_anomalies", 0.85)
        self.assertEqual(report["extra_false_pixels_to_fail"], 0)
        self.assertFalse(report["single_omissions_to_fail"])
