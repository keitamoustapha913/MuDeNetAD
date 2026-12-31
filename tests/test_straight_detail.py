import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.straight_detail import (
    localize,
    project,
    proposals,
    sample,
    straight,
    trace,
)
from normal_parts.straight_detail_results import compare


class FakeNet:
    limits = np.ones(4)

    def field(self, obs):
        values = np.full(obs.shape[:2], -1, "f")
        values[2:5, 1:4] = 0.5
        values[3, 2] = 2
        values[9, 2] = 0.8
        return values, np.zeros(len(obs), int)


class PathTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((30, 40, 3), "B")
        self.path = (
            np.arange(12) + 10,
            np.array([10, 11, 12, 13, 14, 15, 16, 15, 14, 13, 12, 11]),
            5,
        )

    def test_follow_bend(self):
        x, y, _ = self.path
        self.im[y, x] = 255
        data = sample(self.im, self.path, 2)
        self.assertTrue((data[:, 2] == 255).all())
        self.assertFalse((sample(self.im, straight(self.path), 2)[:, 2] == 255).all())
        np.testing.assert_array_equal(
            project(data[:, :, 0] > 0, self.path, self.im.shape[:2]),
            self.im[:, :, 0] > 0,
        )

    def test_only_connected_support(self):
        obs = sample(self.im, self.path, 2)
        _, masks = proposals(FakeNet(), obs, self.path, self.im.shape[:2])
        self.assertEqual(masks[0].sum(), 9)
        self.assertFalse(masks[0][13, 19])
        self.assertTrue((masks[0] <= masks[1]).all() and (masks[1] <= masks[2]).all())
        result = localize(
            FakeNet(), self.im, self.path, 2, np.zeros(self.im.shape[:2], bool)
        )
        np.testing.assert_array_equal(result, masks[1])

    def test_equal_limit_abstains(self):
        net = FakeNet()
        net.limits = np.full(4, 2.0)
        self.assertIsNone(
            proposals(net, sample(self.im, self.path, 2), self.path, (30, 40))
        )

    def test_keep_existing(self):
        old = np.ones((30, 40), bool)
        self.assertIs(localize(None, self.im, self.path, 2, old), old)

    @patch("normal_parts.straight_detail.measure")
    def test_interpolate_through_gap(self, measure):
        strip = np.zeros((15, 18), bool)
        strip[4:9] = True
        strip[:, 6:10] = False
        measure.return_value = (np.array([[1, 0, 1], [30, 0, 1]]), [], strip)
        _, y, width = trace(self.im)
        np.testing.assert_allclose(y, 12.5, atol=0.001)
        self.assertEqual(width, 10)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.base = {"item": (12, [[0, 0]])}
        self.pair = [[2, 3], [5, 7], [7, 10]]
        row = [12, [None, [[None, 2, 1, 1], self.pair]]]
        self.record = {
            "radius": 4,
            "turns": 0,
            "runs": {"42": {"limits": [[1] * 4] * 2, "images": {"item": row}}},
        }

    def audit(self):
        return compare(self.base, self.record, 42)["item"][1]

    def test_selected_width(self):
        masks = self.audit()
        self.assertEqual(masks[-1], [5, 7])
        self.assertEqual(masks[1], [0, 0])

    def test_reject_inconsistent_counts(self):
        self.pair[-1] = [9, 10]
        with self.assertRaises(ValueError):
            self.audit()

    def test_reject_uncalibrated(self):
        self.record["runs"]["42"]["limits"][1][1] = 2
        with self.assertRaises(ValueError):
            self.audit()
