import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.mobile_tip import (
    MobileTip,
    choose,
    core,
    endpoints,
    footprint,
    project,
    train_net,
)
from normal_parts.mobile_tip_results import replay


class MobileTipTests(unittest.TestCase):
    def test_learn_footprint_from_contrast(self):
        patches = np.zeros((8, 2, 49, 40), "B")
        patches[:, 0, 10:39, 2:26] = 190
        self.assertEqual(footprint(patches, 4), 16)
        with self.assertRaises(ValueError):
            footprint(patches * 0, 4)
        self.assertEqual(core(patches, 20).shape, (8, 2, 27, 24))

    def test_network_preserves_random_state(self):
        x = np.zeros((8, 2, 27, 24), "B")
        x[:, 0] = 200
        state = torch.get_rng_state()
        net = train_net(x, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with torch.no_grad():
            scores = net(torch.from_numpy(x[0, :, None]).float() / 128 - 1)
        self.assertGreater(scores[0].item(), scores[1].item())

    def test_project_missing_and_replaced_ends(self):
        ends = np.float32([[40, 60], [120, 60]])
        a = project((140, 180), ends, 0, 30, 20, 16, "box")
        b = project((140, 180), ends, 1, 0, 20, 16, "box")
        self.assertTrue(a[60, 22])
        self.assertFalse(a[60, 104])
        self.assertTrue(b[60, 104])
        self.assertFalse(b[60, 135])

    def test_partner_and_length_confirmation(self):
        for stats in ([], [18, 32, 1], [35, 2, 1], [80, 40, 30]):
            self.assertIsNone(choose(stats, 22, 4, 114, 0))
        self.assertEqual(choose([40, 32, 2], 22, 4, 114, 0), "box")
        self.assertEqual(choose([170, 0, 2], 22, 4, 114, 0), "box")
        self.assertIsNone(choose([170, 0, 2], 22, 4, 114, 25))

    @patch("normal_parts.mobile_tip.strips")
    def test_aligned_rows_sorted_and_end_reversed(self, extract):
        gray = np.tile(np.arange(100, dtype="uint8"), (49, 1))
        grid = np.zeros((49, 100, 2), "f")
        extract.return_value = [(gray, grid), (gray[:, :80], grid[:, :80])]
        model = type("Model", (), {"radius": 20})()
        row = endpoints(model, None)
        self.assertEqual([x[0] for x in row], [80, 100])
        np.testing.assert_array_equal(row[0][3][1], gray[:, 79:39:-1])

    def test_calibration_and_empty_pairs(self):
        model = MobileTip(np.array([100, 140]), 4, 20, 16, None)
        self.assertEqual(model.measure([], None, (32, 32)), ([], {}))
        with self.assertRaises(ValueError):
            model.calibrate([])
        with self.assertRaises(ValueError):
            MobileTip.fit([], 20, 42)

    def test_replay_checks_counts(self):
        rows = {"n": {"x": [10, 0, 0]}}
        data = {
            "n": {
                "limit": 22,
                "tolerance": 4,
                "expected": [114, 165],
                "images": {"x": [10, [40, 32, 2], {"box": [8, 9]}]},
            }
        }
        self.assertEqual(replay(rows, data)["n"]["x"], [10, 8, 9])
        self.assertEqual(rows["n"]["x"], [10, 0, 0])
        data["n"]["images"]["x"][2].clear()
        with self.assertRaises(ValueError):
            replay(rows, data)
