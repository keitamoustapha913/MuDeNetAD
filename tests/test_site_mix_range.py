import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_mix_range import MixRange, count, eligible


class MixRangeTests(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((10, 10), bool)
        self.region[1:9, 1:9] = True
        self.empty = np.zeros_like(self.region)
        self.points = np.array([[2, 2, 2], [4, 4, 1], [6, 6, 1], [0, 0, 0]])
        detector = Mock()
        detector.locate.return_value = self.points[:, :2], self.points[:, 2]
        self.group = SimpleNamespace(
            crowd=SimpleNamespace(
                part=self.region, limit=0, detector=detector, radius=2
            ),
            layouts=np.zeros((1, 3, 2)),
            center=np.zeros(1, "f"),
            scale=np.ones(1, "f"),
            net=torch.nn.Identity(),
        )

    def test_require_complete_confident_group_inside_region(self):
        np.testing.assert_array_equal(
            eligible(self.group, self.points), self.points[:3]
        )
        for i, j, value in [(0, 0, 9), (0, 2, 0), (3, 2, 1)]:
            row = self.points.copy()
            row[i, j] = value
            self.assertIsNone(eligible(self.group, row))

    @patch("normal_parts.site_mix_range.interiorvec", side_effect=lambda im, *_: im)
    def test_fit_ignores_outside_and_uses_both_splits(self, _):
        outside = self.points.copy()
        outside[0, 0] = 0
        with patch(
            "normal_parts.site_mix_range.locate",
            side_effect=[[outside, self.points], [self.points]],
        ):
            bounds = MixRange.learn(
                self.group,
                [np.full((3, 1), 10), np.array([[10], [10], [-10]])],
                [np.array([[10], [-10], [-10]])],
            )
        self.assertEqual(bounds, MixRange(1, 2))
        for votes, abnormal in [
            ([10, 10, 10], True),
            ([-10] * 3, True),
            ([10, -10, 10], False),
            ([10, -10, -10], False),
        ]:
            mask = bounds.predict(self.group, np.array(votes)[:, None], self.empty)
            np.testing.assert_array_equal(mask, self.region if abnormal else self.empty)

    def test_skip_missing_calibration_and_preserve_existing_alarm(self):
        self.assertIsNone(MixRange.learn(self.group, [], []))
        with patch(
            "normal_parts.site_mix_range.locate", return_value=[self.points * 0]
        ):
            self.assertIsNone(MixRange.learn(self.group, [None], [None]))
        prior = self.empty.copy()
        prior[0, 0] = True
        self.assertIs(MixRange(1, 2).predict(self.group, None, prior), prior)
        self.group.crowd.detector.locate.assert_not_called()

    def test_round_sum_of_probabilities_instead_of_thresholding_each_vote(self):
        with patch(
            "normal_parts.site_mix_range.interiorvec", return_value=np.full((3, 1), 0.2)
        ):
            self.assertEqual(count(self.group, None, self.points[:3]), 2)
