import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import pose_pair as pair
from normal_parts import pose_pair_results as replay


class PairTests(unittest.TestCase):
    def setUp(self):
        self.sizes = np.array([80.0, 120.0])
        self.long = (1, 1.0, np.array([40.0, 70.0]), np.array([1.0, 0.0]), None)
        self.image = np.zeros((140, 200), "B")
        self.image[60:81, 40:161] = 200

    def test_interruption_and_reversal(self):
        backward = (1, 1.0, np.array([160.0, 70.0]), np.array([-1.0, 0.0]), None)
        for part in (self.long, backward):
            self.assertEqual(pair.support(self.image, part, self.sizes), 200)
        self.image[:, 90:112] = 0
        self.assertLess(pair.support(self.image, self.long, self.sizes), 100)

    def test_missing_candidate_abstains_and_tie_is_healthy(self):
        params = (self.sizes, None, 20, None, {42: 200, 7: 200})
        values, masks = pair.proposals(
            self.image, {42: [self.long], 7: [self.long] * 2}, params
        )
        self.assertEqual(values, {7: 200.0})
        self.assertFalse(masks)

    def test_neural_vote_can_reverse_the_template(self):
        class Reverse(torch.nn.Module):
            def forward(self, x):
                return torch.tensor([[0.0], [1.0]])

        def similarity(patches, ref, ratio):
            return np.linspace(1, 0, len(patches))

        with patch.object(pair.endpoint_direction, "correlation", similarity):
            template, learned = pair.prefix(
                self.image, self.long, self.sizes, np.zeros((2, 17, 60)), Reverse()
            )
        np.testing.assert_allclose(template[2], -learned[2])

    def test_inspector_needs_two_alarms_and_respects_prior(self):
        previous = self.image > 0
        blank = np.zeros_like(previous)
        image = np.repeat(self.image[:, :, None], 3, axis=2)
        with (
            patch.object(pair, "learn", return_value=(lambda im: {}, None, None)),
            patch.object(pair, "proposals") as masks,
        ):
            predict = pair.inspector(None, 42)
            self.assertIs(predict(image, previous), previous)
            masks.assert_not_called()
            masks.return_value = ({}, {42: [blank, previous]})
            self.assertIs(predict(image, blank), blank)
            masks.return_value = ({}, {42: [blank, previous], 7: [blank, blank]})
            self.assertIs(predict(image, blank), previous)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.base = {"key": (10, [[0, 0]])}
        self.scores = {"42": 100, "7": 110}
        self.pair = [[10, 4, 5], [10, 7, 9]]
        self.record = {
            "normal": [self.scores],
            "test": {"key": [{"42": 90, "7": 110}, {"42": self.pair}]},
        }

    def test_single_and_joint_replay(self):
        out = replay.compare(self.base, self.record, 42)
        self.assertEqual(out["key"][1], [[0, 0], [7, 9], [0, 0], [0, 0]])
        self.record["test"]["key"] = [
            {"42": 90, "7": 95},
            {"42": self.pair, "7": self.pair},
        ]
        self.assertEqual(
            replay.compare(self.base, self.record, 42)["key"][1][-2:], [[4, 5], [7, 9]]
        )
        self.base["key"] = (10, [[1, 1]])
        self.assertEqual(
            replay.compare(self.base, self.record, 42)["key"][1], [[1, 1]] * 4
        )

    def test_reject_inconsistent_alarms_and_invalid_scores(self):
        for value in (float("nan"), -1, 300, 100):
            self.record["test"]["key"][0]["42"] = value
            with self.assertRaises(ValueError):
                replay.compare(self.base, self.record, 42)
