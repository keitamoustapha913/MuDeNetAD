import unittest

import numpy as np
import torch

from normal_parts.role_sharpness import calibrate, experiment, position
from normal_parts.shared_completion import LayoutMemory
from normal_parts.soft_layout import OccupancyNet


class SharpnessTest(unittest.TestCase):
    def test_equal_candidates_keep_unmodified_scale(self):
        points = torch.ones(5, 3, 2)
        self.assertEqual(calibrate(torch.zeros(5, 3), points, np.ones((5, 2))), 1)

    def test_learn_only_from_validation(self):
        scores = torch.tensor([[0.1, 0.0, 0.0]])
        points = torch.tensor([[[0.0, 0.0], [15.0, 30.0], [15.0, 30.0]]])
        gain = calibrate(scores, points, np.zeros((1, 2)))
        self.assertGreater(gain, 1)
        self.assertLess(
            position(scores, points, gain).norm(), position(scores, points, 1).norm()
        )
        broad = position(scores, points, 1)
        self.assertEqual(calibrate(scores, points, broad), 1)

    def test_order_and_constant_offset_invariance(self):
        scores = torch.tensor([[1.0, 2.0, 3.0]])
        points = torch.tensor([[[1.0, 5.0], [4.0, 5.0], [7.0, 5.0]]])
        torch.testing.assert_close(
            position(scores, points, 4),
            position(scores.flip(1) + 20, points.flip(1), 4),
        )

    def test_calibration_rejects_missing_or_invalid_evidence(self):
        for scores in [torch.empty(0, 2), torch.tensor([[0.0, float("nan")]])]:
            with self.assertRaises(ValueError):
                calibrate(scores, torch.ones(1, 2, 2), np.ones((1, 2)))

    def test_survivor_permutation_keeps_predictions(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(24, 3, 2)) + np.array([[10, 10], [20, 10], [10, 20]])
        memory = LayoutMemory.learn(points[:16])
        model = OccupancyNet()
        predict, settings = experiment([], 42, model, memory, points[16:20])
        visible = points[20:, :2]
        scores = predict(visible)
        other = predict(visible[:, ::-1].copy())
        self.assertGreaterEqual(settings["gain"], 1)
        for k in scores:
            np.testing.assert_allclose(scores[k], other[k], atol=1e-5)
