import unittest
from unittest.mock import Mock

import numpy as np

from dense_rescue import DenseRescue, dense_scores, ratios, region
from dense_rescue_audit import evaluate
from dense_rescue_check import diagnostic
from patch_context import PatchContext


class RescueTests(unittest.TestCase):
    def test_batch_matches_individual_context_including_chunk_boundary(self):
        images = np.random.default_rng(42).integers(
            256, size=(3, 48, 48, 3), dtype=np.uint8
        )
        net = PatchContext(images, 42, steps=1)
        result = dense_scores(net, images[0])
        for pos in [(0, 0), (42, 32), (47, 47)]:
            self.assertAlmostEqual(result[pos], net.score(images[0], pos), places=5)

    def test_calibration_leaves_one_out_and_keeps_ties(self):
        fields = np.zeros((3, 8, 8), dtype="f")
        fields[:, 2, 2] = [20, 40, 40]
        fields[0, 7, 7] = 100
        values, scale = ratios(fields)
        np.testing.assert_allclose(values[:, 2, 2], [1 / 3, 2 / 3, 2 / 3])
        self.assertEqual(values[0, 7, 7], 5)
        self.assertEqual(scale[7, 7], 120)

    def test_empty_only_and_strict_threshold(self):
        detector = DenseRescue.__new__(DenseRescue)
        detector.limits = {"joint": 5}
        field = np.zeros((8, 8), "f")
        field[5, 5] = 5
        detector.fields = Mock(return_value={"joint": field})
        base = np.zeros((32, 32), bool)
        self.assertIs(detector.review(None, base), base)
        field[5, 5] = 6
        mask = detector.review(None, base)
        self.assertTrue(mask.any())
        self.assertIs(detector.review(None, mask), mask)
        self.assertEqual(detector.fields.call_count, 2)

    def test_diagnostic_rank_does_not_select_prediction(self):
        field = np.zeros((8, 8), "f")
        field[1, 1] = 3
        field[6, 6] = 2
        truth = np.zeros((8, 8), bool)
        truth[6, 6] = True
        pred = region(field, truth.shape)
        peak, counts, rank, inside = diagnostic(field, pred, truth, 4)
        self.assertEqual((peak, rank, inside), (0.75, 2, 0.5))
        self.assertEqual(counts[1], 0)

    def test_count_replay_and_missing_record(self):
        base = {
            "good/0": [0, 0, 0],
            "structural_anomalies/0": [4, 0, 0],
            "logical_anomalies/0": [2, 2, 2],
        }
        methods = ["local", "context", "joint"]
        run = {
            "limits": dict.fromkeys(methods, 2),
            "rows": {
                "good/0": {key: [1, [0, 0, 5], None, None] for key in methods},
                "structural_anomalies/0": {
                    key: [2, [4, 3, 3], 1, 2] for key in methods
                },
            },
        }
        report = evaluate(base, run)["joint"]
        self.assertEqual(report["accepted"], ["structural_anomalies/0"])
        self.assertEqual(report["metrics"]["combined"]["overlap"], 2)
        del run["rows"]["good/0"]
        with self.assertRaises(ValueError):
            evaluate(base, run)
