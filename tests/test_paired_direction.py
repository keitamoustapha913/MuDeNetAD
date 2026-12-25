import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.paired_direction import PairedDirection, direction, fit, sample
from normal_parts.paired_direction_check import assemble


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((280, 320, 3), "uint8")
        self.points = np.float32([[120, 100], [180, 150]])
        inventory = Mock(radius=20)
        inventory.model.locate.return_value = self.points, np.zeros(2)
        self.pair = SimpleNamespace(
            inventory=inventory, extent=Mock(), correct_axis=True
        )
        self.detector = PairedDirection(Mock(), 2.0, 24)

    def test_interpolate_through_zero_and_ignore_opposite_peak(self):
        scores = torch.full((2, 120), -100.0)
        scores[0, [119, 0]] = 10
        scores[0, 60] = 9.99
        scores[1, [30, 31]] = 10
        np.testing.assert_allclose(direction(scores), [-1.5, 91.5], atol=0.001)

    def test_axes_are_relative_to_each_detected_point(self):
        views, grid = sample(
            self.image, self.points, 20, np.array([[0], [90]]), compact=False
        )
        self.assertEqual(views.shape, (2, 1, 49, 106))
        np.testing.assert_allclose(grid[:, 0, 24, 5], self.points)
        np.testing.assert_allclose(
            grid[:, 0, 24, 35] - self.points, [[60, 0], [0, 60]], atol=0.001
        )
        _, anchors, truth = assemble(self.image, grid[:, 0], [54, 81], 20, 90)
        np.testing.assert_allclose(anchors, [[240, 260], [240, 220]], atol=0.001)
        np.testing.assert_allclose(truth, [90, -90])

    def test_only_eligible_decisions_and_confident_pairs(self):
        self.detector.estimate = Mock(return_value=(np.array([0, 180]), 1.99))
        self.assertIsNone(self.detector.repair(self.image, self.pair, ["local_damage"]))
        self.detector.estimate.assert_not_called()
        for events in ([], ["paired_appearance"], ["boundary"]):
            self.assertIsNone(self.detector.repair(self.image, self.pair, events))
        self.pair.extent.project.assert_not_called()

    def test_keep_agreed_target_and_reconsider_changed_target(self):
        self.detector.estimate = Mock(return_value=(np.array([0, 180]), 2.0))
        extent = self.pair.extent
        extent.intervals.side_effect = [
            [(0, 31, 54)],
            [(0, 32, 54)],
            [(0, 31, 54)],
            [(0, 54, 81), (1, 54, 81)],
        ]
        with patch(
            "normal_parts.paired_direction.lengths", return_value=np.array([[31, 81]])
        ):
            self.assertIsNone(
                self.detector.repair(self.image, self.pair, ["paired_appearance"])
            )
            self.assertIs(
                self.detector.repair(self.image, self.pair, ["paired_appearance"]),
                extent.project.return_value,
            )
        extent.project.assert_called_once()

    def test_missing_context_and_scarce_examples(self):
        self.assertIsNone(PairedDirection.learn(None, [], [self.image], 42))
        self.assertIsNone(PairedDirection.learn(self.pair, [], [], 42))
        self.assertIsNone(PairedDirection.learn(self.pair, [], [self.image], 42))

    def test_repeatable_direction_training(self):
        samples = np.zeros((2, 2, 120, 17, 30), np.uint8)
        samples[:, :, 4:7] = 200
        angles = [[15, 15], [15, 15]]
        with torch.random.fork_rng(devices=[]):
            a = fit(samples, angles, 42, steps=2)
            b = fit(samples, angles, 42, steps=2)
        for u, v in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(u, v))
