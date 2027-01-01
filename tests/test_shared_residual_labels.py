import unittest
from unittest.mock import patch

import torch

from normal_parts import shared_residual_labels as labels
from normal_parts import shared_residual_labels_report as report


class LabelTests(unittest.TestCase):
    def test_conflicting_targets_are_discounted_together(self):
        y = torch.tensor([[0, 1], [1, 1], [0, 0], [1, 0]])
        self.assertEqual(labels.weights(y, 0.0).flatten().tolist(), [2, 0, 0, 2])
        w = labels.weights(y, 0.25)
        self.assertAlmostEqual(w.mean().item(), 1.0)
        self.assertEqual(w[1] / w[0], 0.25)

    def test_training_excludes_validation_from_labels_but_calibrates_on_it(self):
        review = labels.Review(None, [], [], 0, 42)
        x = torch.zeros(3, 2, 2, 4, 80)
        y = torch.tensor([[0.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
        x[2] = 1.0
        matches = [[(0.8,), (0.9,)], [(0.65,), (0.75,)], [(0.98,), (0.5,)]]
        with (
            patch.object(labels, "fit") as fit,
            patch.object(
                labels, "confidence", return_value=torch.tensor([0.0, 0.4, 0.9])
            ),
        ):
            review.train_review(x, y, 2, 42, matches)
            for call in fit.call_args_list:
                self.assertEqual(len(call.args[0]), 2)
                self.assertFalse(call.args[0].any())
            self.assertEqual(
                fit.call_args.kwargs["label_weight"].flatten().tolist(), [2, 0]
            )
        self.assertAlmostEqual(review.bounds["original"], 0.9)
        self.assertAlmostEqual(review.bounds["match"], 0.65)
        self.assertAlmostEqual(review.bounds["complete"], 0.45)

    def test_keep_original_and_require_both_checks_for_new_alarms(self):
        review = labels.Review(None, [], [], 0, 42)
        review.nets = {"original": None, "masked": None}
        review.bounds = {"original": 0.9, "masked": 0.7, "match": 0.8, "complete": 0.5}

        def decision(original, masked, q):
            with patch.object(
                labels,
                "confidence",
                side_effect=[torch.tensor(original), torch.tensor(masked)],
            ):
                return "confirmed" in review.accepted([(0.99,), (q,)], None, None)

        self.assertTrue(decision(0.95, 0.1, 0.1))
        self.assertTrue(decision(0.8, 0.8, 0.8))
        self.assertFalse(decision(0.8, 0.6, 0.8))
        self.assertFalse(decision(0.8, 0.8, 0.5))
        self.assertFalse(decision(0.8, 0.8, 0.625))

    def test_report_rejects_changed_previous_score(self):
        with (
            patch.object(
                report.Path, "read_text", return_value="set 7 4 complete 80\n"
            ),
            patch.object(report, "run", return_value=["set 7 4 original 79"]),
            patch("builtins.print"),
            self.assertRaisesRegex(ValueError, "Previous length"),
        ):
            report.report([])


class RecoveryTests(unittest.TestCase):
    def test_only_new_logical_hits_count(self):
        tag = "logical_anomalies"
        before = [(tag, 10, 0, 0)] * 3 + [
            (tag, 10, 1, 1),
            ("structural_anomalies", 10, 0, 0),
        ]
        after = [
            (tag, 10, 5, 10),
            (tag, 10, 9, 10),
            (tag, 10, 0, 0),
            (tag, 10, 10, 10),
            ("structural_anomalies", 10, 9, 10),
        ]
        self.assertEqual(report.recovered(before, after), (2, 1, 1, 70.0))
        self.assertEqual(report.recovered(after, after), (0, 0, 0, None))
        with self.assertRaises(ValueError):
            report.recovered(before, after[:-1])
