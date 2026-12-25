import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from normal_parts.band_confidence import BandConfidence, ProposalScore
from normal_parts.band_confidence_results import check_counts, run, stress
from normal_parts.film_context import VIEWS


class ConfidenceTests(unittest.TestCase):
    def test_limit_includes_validation_and_distractors(self):
        normal = np.full((10, 3), -2.0)
        held = np.zeros((3, 3))
        positive = -normal
        blobs = np.ones((4, 3))
        model = ProposalScore.learn((normal, held, positive, blobs))
        self.assertEqual(model.limit, model.score(blobs).max())
        self.assertGreater(model.score(positive).min(), model.limit)
        other = ProposalScore.learn((normal, positive, positive, blobs))
        np.testing.assert_array_equal(other.weights, model.weights)
        self.assertGreater(other.limit, model.limit)

    def test_crossed_evidence(self):
        models = {k: Mock(limit=0) for k in VIEWS}
        for m, v in zip(
            models.values(), [[0.0, 0.0], [8.0, -10.0], [-10.0, 8.0]], strict=True
        ):
            m.scores.return_value = np.array(v)
        poses = np.array([[1, 0, 0, -2, 2, 10, 10, 7], [1, 90, 0, -2, 2, 30, 30, 7]])
        model = BandConfidence(
            models, ProposalScore(np.array([1.0, 1.0, 1.0, 0.0]), 0), 0
        )
        masks, _ = model.candidates((50, 50), (None, poses))
        self.assertEqual(set(masks), {"fixed"})
        self.assertEqual(model.candidates((50, 50), None), ({}, {}))

    def test_unknown_trial_and_impossible_counts(self):
        for trial, counts in [("7", [1, 1]), ("42", [2, 1]), ("42", [0, 0])]:
            with self.assertRaises(ValueError):
                check_counts({"x": [2, {trial: {"fixed": counts}}]}, {"42": {}})

    def test_stress_counts_misses_in_mean(self):
        result = stress(
            {"1": [10, {}], "2": [10, {"7": {"fixed": [10, 10]}}]}, "7", "fixed"
        )
        self.assertEqual(result, {"images": 2, "hits": 1, "alarms": 1, "mean": 50.0})

    def test_replay(self):
        data = run(Path(__file__).resolve().parents[1])["breakfast_box"]
        for seed, trials in data.items():
            self.assertEqual(len(trials), 4)
            self.assertIn("structural_anomalies/013", trials[seed]["fixed"]["changes"])
