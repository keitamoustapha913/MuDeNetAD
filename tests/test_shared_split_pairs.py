import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_split_pairs as pairs


class SplitPairsTest(unittest.TestCase):
    def setUp(self):
        self.z = np.full((40, 40), -5.0, "f")
        self.a = self.z > 0
        self.a[16:19, 16:19] = True
        self.b = self.z > 0
        self.b[24:27, 24:27] = True
        self.ranker = Mock(limit=1.0)
        self.ranker.scores.return_value = [2.0]
        self.review = pairs.PairReview(
            [], None, {0: np.array([3, 5, 9])}, None, self.ranker, 6
        )
        self.props = [(self.a, np.array([2, 4, 8])), (self.b, np.array([1, 5, 5]))]

    def test_features_do_not_depend_on_mark_order(self):
        a, b = [v for _, v in self.props]
        np.testing.assert_array_equal(pairs.features(a, b), [4, 5, 1, 2])
        np.testing.assert_array_equal(pairs.features(a, b), pairs.features(b, a))

    def test_positive_pair_requires_both_marks_to_cover_simulated_damage(self):
        for target, expected in [(self.a, 0), (self.a | self.b, 1)]:
            with (
                patch.object(pairs, "response", return_value=[self.z]),
                patch.object(pairs, "candidates", return_value=self.props),
            ):
                ((_, y),) = pairs.observations(None, [(None, target.astype("f"))])
                self.assertEqual(y, expected)

    def test_one_class_or_no_calibration_keeps_previous_model(self):
        x = np.ones(4, "f")
        self.assertIsNone(pairs.Ranker.fit([(x, 1.0)], [x], 42))
        self.assertIsNone(pairs.Ranker.fit([(x, 1.0), (x, 0.0)], [], 42))

    def test_calibration_rejects_all_seen_pairs_and_preserves_rng(self):
        x = np.zeros(4, "f")
        state = torch.random.get_rng_state()
        obj = pairs.Ranker.fit([(x, 0.0), (x + 2, 1.0)], [x, x + 0.2], 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(obj.scores([x, x + 0.2]).max(), obj.limit)
        self.assertGreater(obj.scores([x + 2])[0], obj.limit)

    def masks(self):
        out = dict.fromkeys(self.review.modes, None)
        with patch.object(pairs, "candidates", return_value=self.props):
            for m, flags in self.review.decisions(0, None, self.z):
                for name, accepted in zip(self.review.modes, flags, strict=True):
                    if accepted:
                        out[name] = m
        return out

    def test_joint_requires_both_scores_above_limit(self):
        np.testing.assert_array_equal(self.masks()["joint"], self.a | self.b)
        self.ranker.limit = 2
        self.assertIsNone(self.masks()["joint"])
        self.ranker.limit = 1
        self.review.texture_limit = 9
        self.assertIsNone(self.masks()["joint"])

    def test_strong_single_survives_without_expansion(self):
        self.props = self.props[:1]
        self.review.thresholds[0][0] = 1
        self.z[19, 18] = -0.5
        np.testing.assert_array_equal(self.masks()["joint"], self.a)

    def test_no_pair_model_delegates_to_old_inspector(self):
        old = Mock()
        self.assertIs(
            pairs.Inspector(old, None).predict(None), old.predict.return_value
        )

    def test_selective_outline_matches_control(self):
        self.z[19, 18] = -0.5
        for strength in [0, 1.5, 4]:
            self.review.thresholds[0] = np.array([strength, 0, 1])
            obj = pairs.SelectiveReview([], None, self.review.thresholds)
            expected = self.masks()["selective"]
            with patch.object(pairs, "candidates", return_value=self.props):
                ((out, _),) = obj.decisions(0, None, self.z)
            np.testing.assert_array_equal(out, expected)
            self.assertEqual(bool(out[19, 18]), strength > 1)

    def test_neural_experiment_falls_back_when_uncalibrated(self):
        old = Mock()
        self.assertIs(
            pairs.PairExperiment(old, None).predict(None), old.predict.return_value
        )
