import unittest

import numpy as np
import torch

from normal_parts.ray_inventory import (
    RayInventory,
    difference_band,
    prepare,
    project,
    sample,
)
from normal_parts.ray_inventory_results import measure


class RayTest(unittest.TestCase):
    def test_refined_sampling_includes_original(self):
        image = np.random.default_rng(42).integers(
            256, size=(91, 120, 3), dtype=np.uint8
        )
        points = np.array([[45.5, 50], [6, 33]])
        regular = sample(image, points, 5)
        np.testing.assert_array_equal(regular, sample(image, points, 5, 144)[:, ::2])
        self.assertEqual(prepare(regular[None]).shape, (1, 2, 72, 40))

    def test_pose_equivariance_and_unordered_roles(self):
        net = RayInventory()
        x = torch.randn(6, 3, 72, 40)
        a, w = net(x)
        b, v = net(x.flip(1).roll(8, 2))
        torch.testing.assert_close(a.flip(1), b)
        torch.testing.assert_close(w.flip(1).roll(8, 2), v)

    def test_profile_band_ignores_sign_convention(self):
        x = np.zeros((20, 2, 40))
        x[:, 0, 12:20] = 5
        labels = np.tile([1, -1], (20, 1))
        self.assertEqual(difference_band(x, labels), [12, 20])
        self.assertEqual(difference_band(x, -labels), [12, 20])
        self.assertIsNone(difference_band(x, np.ones_like(labels)))

    def test_project_only_surplus_role(self):
        points = np.array([[20, 20], [10, 10]])
        mask = project((90, 90), points, [0, 18], [True, False], 10, [4, 12], 72)
        self.assertTrue(mask[20, 40])
        self.assertFalse(mask[30, 10])
        self.assertFalse(mask[20, 20])

    def test_frozen_radial_weights_and_repeatable_fit(self):
        x = torch.randn(8, 2, 36, 40)
        a = RayInventory.fit(x, 7, fixed=True, steps=4)
        torch.testing.assert_close(a.direction, torch.zeros(40))
        b = RayInventory.fit(x, 7, steps=4)
        c = RayInventory.fit(x, 7, steps=4)
        self.assertGreater(float(b.direction.detach().std()), 0)
        torch.testing.assert_close(b(x), c(x))

    def test_replay_preserves_nonempty_compact_masks(self):
        rows = {
            "good/0": [0, {"m": [1, 0, 0]}],
            "logical_anomalies/0": [10, {"m": [2, 1, 6]}],
            "structural_anomalies/0": [3, {"m": [0, 0, 2]}],
        }
        prior = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [10, 10, 10],
            "structural_anomalies/0": [3, 0, 0],
        }
        result = measure({"images": rows}, "m", prior)
        self.assertEqual(result["joint"]["logical_anomalies"]["dice"], 100)
        self.assertLess(result["standalone"]["logical_anomalies"]["dice"], 20)
