import copy
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.outline_pairs import (
    OutlineRanker,
    RankedEdgeDetector,
    candidates,
    describe,
    fit_shared,
    paste,
    training,
)
from normal_parts.outline_pairs_results import audit, decisions


class TestOutlinePairs(unittest.TestCase):
    def setUp(self):
        a = np.zeros((20, 20), bool)
        a[:10, :10] = True
        b = np.ones_like(a)
        self.items = [(a, np.zeros(24), 1.2), (b, np.ones(24), 1.1)]
        self.row = [
            400,
            [[100, 100], [400, 400]],
            describe(self.items).tolist(),
            [400, 400],
        ]

    def test_features_match_order(self):
        x, y = training({"a": self.row})
        torch.testing.assert_close(
            x[:, :3], torch.tensor([[1.0, 0.25, 0.2], [0.25, 1.0, 0.8]])
        )
        torch.testing.assert_close(y, torch.tensor([0.4, 1.0]))
        self.assertEqual(describe(self.items[:1]).shape, (0, 9))

    def test_repeatable_without_real_examples(self):
        rows = {"a": self.row}
        a = fit_shared([rows], 42)
        b = fit_shared([rows], 42)
        self.assertEqual(a.choose(self.row[2]), 1)
        self.assertEqual(a.choose(self.row[2]), b.choose(self.row[2]))
        self.assertIsNone(a.choose([]))
        with self.assertRaises(ValueError):
            fit_shared([], 42)

    def test_decision_does_not_read_truth(self):
        net = OutlineRanker()
        row = copy.deepcopy(self.row)
        row[0] = 1
        row[1] = [[0, 100], [1, 400]]
        self.assertEqual(
            decisions(row, {"net": net})["net"][1],
            decisions(self.row, {"net": net})["net"][1],
        )

    def test_stable_ties_and_exact_recheck(self):
        memory = Mock()
        memory.raw.query.return_value = (np.array([3, 3, 3, 0]), None)
        memory.distances.return_value = np.array([[2, 2], [2, 2], [1, 3]])
        memory.limits = np.ones(2)
        shapes = [np.int32([[[i, 0]], [[i, 4]], [[i + 3, 4]]]) for i in range(4)]
        x = np.arange(96).reshape(4, 24)
        with patch("normal_parts.outline_pairs.observe", return_value=(shapes, x)):
            items = candidates(memory, np.zeros((8, 8, 3), np.uint8))
        self.assertEqual([v[1][0] for v in items], [0, 24])
        np.testing.assert_array_equal(memory.distances.call_args.args[0], x[:3])

    def test_synthetic_target(self):
        image = np.zeros((100, 100, 3), np.uint8)
        cv.circle(image, (30, 30), 15, (220, 200, 200), -1)
        before = image.copy()
        changed, mask = paste(image, np.random.default_rng(42))
        np.testing.assert_array_equal(before, image)
        self.assertTrue(mask.any())
        self.assertGreater(np.abs(changed.astype(float) - image)[mask].mean(), 0)

    def test_existing_prediction_preserved(self):
        prior = Mock()
        prior.predict.return_value = self.items[0][0]
        network = Mock()
        detector = RankedEdgeDetector(prior, Mock(), network)
        self.assertIs(detector.predict(None), prior.predict.return_value)
        network.predict.assert_not_called()

    def test_audit_rejects_bad_pair(self):
        good = [0, [], [], None]
        record = {
            "images": {"good/0": good},
            "limits": [1, 1],
            "train": {"0": self.row},
            "stress": {"0": self.row},
            "validation": {},
        }
        ref = {"images": {"good/0": [0, {}]}, "limits": [1, 1]}
        audit(record, ref)
        self.row[2][0][0] = 0.5
        with self.assertRaises(ValueError):
            audit(record, ref)

    def test_archive(self):
        from pathlib import Path

        from normal_parts.outline_pairs_results import run

        reports = run(Path("."))
        for report in reports.values():
            summary = report["summary"]
            self.assertEqual(summary["good"]["pairs"], 0)
            self.assertEqual(summary["stress"]["images"], 575)
            self.assertEqual(summary["structural_anomalies"]["pairs"], 31)
            for record in report["products"].values():
                updates = record["updates"]
                for method in ("held", "shared", "pairwise"):
                    self.assertEqual(updates[method], updates["enclosing"])
