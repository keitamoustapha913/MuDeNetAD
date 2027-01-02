import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_repeat_pose import (
    Inspector,
    Pose,
    Repeat,
    Track,
    describe,
    paint,
    refine,
    separate,
)


class RepeatPoseTest(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(scale=1.0, ends=(100, 151))
        self.check = Repeat(self.model, None, 1, 0.999)
        self.shape = (240, 240)
        self.prior = np.eye(240, dtype=bool)

    def pose(self, y, offset=0):
        x = np.arange(184)
        crop = np.full((33, 184), 100, dtype="B")
        crop[10 + offset : 23 + offset] = (
            130 + 80 * np.cos(2 * np.pi * x * 7 / 32)
        ).astype("B")
        return Pose(0.9, np.array([35.0, y]), np.array([1.0, 0.0]), crop)

    def test_texture_center_follows_offset(self):
        p = self.pose(60, 4)
        q, u = refine(p, 100)
        np.testing.assert_allclose(q, [35, 64], atol=0.01)
        np.testing.assert_allclose(u, p.axis, atol=0.01)

    def test_same_item_seen_in_reverse(self):
        first = self.pose(60)
        reverse = self.pose(60)
        reverse.axis = -first.axis
        reverse.origin = first.origin + first.axis * 120
        self.assertFalse(separate([first, reverse], 100, 1))
        self.assertTrue(separate([first, self.pose(100)], 100, 1))

    def test_no_repetition(self):
        p = self.pose(50)
        p.crop.fill(100)
        self.assertIsNone(describe([p, p], self.model.ends))
        self.assertFalse(separate([p, self.pose(90)], 100, 1))

    def test_pair_marks_only_difference(self):
        poses = [self.pose(50), self.pose(100)]
        mask = paint(poses, [1, 1], self.model.ends, self.shape)
        for y in (50, 100):
            self.assertTrue(mask[y, 160])
            self.assertFalse(mask[y, 85])

    def test_surplus_marks_repeated_items_only(self):
        poses = [self.pose(50), self.pose(100), self.pose(150)]
        mask = paint(poses, [0, 1, 0], self.model.ends, self.shape)
        self.assertFalse(mask[100].any())
        for y in (50, 150):
            self.assertTrue(mask[y, 35] and mask[y, 100])
            self.assertFalse(mask[y, 175])

    def test_suppressed_revisions_preserve_prior(self):
        for ys, labels, conf in [
            ([50, 55], [1, 1], 1.0),
            ([50, 100], [0, 1], 1.0),
            ([50, 100], [0, 0], 0.999),
            ([50, 100, 150], [0, 0, 0], 1.0),
        ]:
            group = [Track([self.pose(y)] * 2, np.ones(9), 0) for y in ys]
            with patch.object(
                self.check, "labels", return_value=(np.array(labels), conf)
            ):
                self.assertIs(self.check.decide(group, self.prior)["joint"], self.prior)

    def test_abstain_without_training_pairs(self):
        self.assertIsNone(Repeat.fit(self.model, [[]], 1, 42))
        self.assertIsNone(Repeat.learn(None, [], [], 42))
        self.assertIs(self.check.decide([], self.prior)["joint"], self.prior)
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(None), self.prior)
