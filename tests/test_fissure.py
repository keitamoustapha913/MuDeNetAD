import unittest

import numpy as np
import torch

from normal_parts.fissure import cutoff, outline, overlap_loss, predict, simulate
from normal_parts.fissure_results import replay


class FissureTests(unittest.TestCase):
    def test_simulation_marks_only_changed_observations(self):
        x = torch.full((8, 3, 32, 32), 200.0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            out, mask = simulate(x)
        torch.testing.assert_close(x[:, 1:], out[:, 1:])
        self.assertTrue((mask >= 0).all() and (mask <= 1).all())
        self.assertTrue((out[:, 0][mask == 0] == 200).all())
        self.assertTrue((out[:, 0][mask > 0.5] < 200).all())

    def test_overlap_loss_rewards_correct_pixels(self):
        x = torch.eye(16)[None]
        p = (x - 0.5) * 40
        self.assertLess(overlap_loss(p, x), overlap_loss(-p, x))
        self.assertTrue(torch.isfinite(overlap_loss(-p, torch.zeros_like(x))))

    def test_outline_follows_only_nearby_component(self):
        p = np.zeros((25, 25))
        p[0:4, 1:6] = 0.8
        p[15:23, 12:19] = 1
        self.assertEqual(outline(p, (0, 0), 0.5).sum(), 20)
        self.assertFalse(outline(p, (10, 0), 0.5).any())
        self.assertFalse(outline(p, (0, 0), 0.8).any())
        self.assertEqual(cutoff([0, 0.3, 0.2]), 0.1)

    def test_prior_is_protected(self):
        a = np.eye(10, dtype=bool)
        self.assertIs(predict(None, None, None, None, None, a), a)

    def test_replay_validates_accepted_locations_and_thresholds(self):
        rows = {"a": {"x": [10, 0, 0], "y": [10, 2, 3], "z": [10, 0, 0]}}
        evidence = {
            "a": {"cut": [2, 2], "images": {k: [10, [[4, 4]], {}] for k in rows["a"]}}
        }
        evidence["a"]["images"]["z"][1] = [[1, 4]]
        data = {
            "a": {
                "curve": [0.4] * 19,
                "images": {k: [10, [[8, 9], [7, 10]]] for k in ("x", "y")},
            }
        }
        self.assertEqual(
            replay(rows, evidence, data)["a"], {**rows["a"], "x": [10, 8, 9]}
        )
        self.assertEqual(replay(rows, evidence, data, True)["a"]["x"], [10, 7, 10])
        del data["a"]["images"]["x"]
        with self.assertRaises(ValueError):
            replay(rows, evidence, data)
