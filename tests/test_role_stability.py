import unittest

import numpy as np
import torch

from normal_parts.role_stability import resample, study
from normal_parts.shared_completion import LayoutMemory
from normal_parts.soft_layout import OccupancyNet


class RoleStabilityTest(unittest.TestCase):
    def test_ties_prefer_less_sharpening(self):
        self.assertEqual(resample(torch.ones(8, 3)), {1: 1000})
        self.assertEqual(resample(torch.tensor([[2.0], [1.0], [1.0]])), {2: 1000})

    def test_resample_complete_photos(self):
        # Four equally likely ordered samples. Only (1,1) favors the second gain.
        loss = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        counts = resample(loss)
        self.assertEqual(counts, resample(loss))
        self.assertEqual(sum(counts.values()), 1000)
        self.assertTrue(200 < counts[2] < 300)

    def test_reject_invalid_observations(self):
        for loss in (torch.empty(8, 0), torch.tensor([[float("nan")]])):
            with self.assertRaises(ValueError):
                resample(loss)

    def test_unseen_photos_cannot_change_calibration(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(30, 3, 2)) + np.array([[10, 10], [20, 10], [10, 20]])
        memory = LayoutMemory.learn(points[:20])
        net = OccupancyNet()
        a = study(net, memory, points[20:25], points[25:])
        b = study(net, memory, points[20:25], points[25:] + 1000)
        self.assertEqual(a["bootstrap"], b["bootstrap"])
        self.assertEqual(a["gain"], b["gain"])
        self.assertEqual(b["count"], 15)
        self.assertGreater(b["errors"]["held"]["rmse"], a["errors"]["held"]["rmse"])

    def test_control_and_repeat_are_both_required(self):
        from normal_parts.role_sharpness_results import METHODS, audit

        row = {"deletions": 12, "gain": 1, "rmse": dict.fromkeys(METHODS, 1.0)}
        spread = {
            "gain": 1,
            "count": 12,
            "bootstrap": {"1": 1000},
            "errors": {"held": {"rmse": 1.0}, "calibrated": {"rmse": 1.0}},
        }
        old = {"good": {"count": 12, "errors": {"held": 1.0, "strongest": 1.0}}}
        audit(row, spread, old)
        for method in ("strongest", "calibrated"):
            changed = {**row, "rmse": {**row["rmse"], method: 2.0}}
            with self.assertRaises(ValueError):
                audit(changed, spread, old)
