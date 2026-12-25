import unittest
from pathlib import Path

import numpy as np

from normal_parts.contact_confidence import Confidence, features
from normal_parts.contact_confidence_results import run


class ConfidenceTests(unittest.TestCase):
    def test_hide_only_dominant_neighborhood(self):
        z = np.broadcast_to(np.arange(65), (2, 65)).copy()
        z[1] = z[1, ::-1]
        np.testing.assert_array_equal(features(z), [[64, 60]] * 2)
        np.testing.assert_array_equal(features(z, hide=True), [[55, 51]] * 2)
        self.assertEqual(z.max(), 64)

    def test_hidden_peak_at_middle(self):
        z = -abs(np.arange(65)[None] - 32)
        np.testing.assert_array_equal(features(z, hide=True), [[-9, -11]])

    def test_invalid_profiles(self):
        for z in [np.ones((2, 20)), np.full((2, 65), np.nan)]:
            with self.assertRaises(ValueError):
                features(z)

    def test_fit_and_readout_with_swapped_sides(self):
        train = np.random.default_rng(42).normal(-4, 0.2, (128, 65))
        train[:, 20:25] += 7
        for peak in (False, True):
            model = Confidence.learn(train[:100], train[100:], peak_only=peak)
            positive = features(train[:2])
            negative = features(train[:2], hide=True)
            self.assertFalse(model.missing(positive))
            pair = np.stack([positive[0], negative[1]])
            self.assertTrue(model.missing(pair))
            self.assertTrue(model.missing(pair[::-1]))

    def test_replay_preserves_primary_corrections(self):
        result = run(Path(__file__).resolve().parents[1])
        for seed, trials in result["trials"]["splicing_connectors"].items():
            self.assertEqual(trials[seed]["margin"], trials[seed]["learned"])
            for trial in trials.values():
                if not trial["enabled"]:
                    self.assertFalse(trial["learned"]["changes"])
