import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.peak_overflow import candidates, duplicates, learn
from normal_parts.peak_overflow_results import METHODS, replay


class OverflowTest(unittest.TestCase):
    def test_only_implicated_positions_expand(self):
        points = np.array([[0, 1], [9, 9], [0, 2], [9, 7]])
        labels = np.array([0, 1, 0, 1])
        np.testing.assert_array_equal(
            duplicates(points, points[[2]], labels), points[[0, 2]]
        )
        self.assertEqual(len(duplicates(points, [], labels)), 0)

    def test_lower_ranked_peak_recovered_if_confident(self):
        p = np.arange(10).reshape(5, 2)
        s = np.array([8, 7, 5, 4, -1])
        model = SimpleNamespace(
            count=2,
            locate=lambda _: (p[:3], s[:3]),
            candidates=lambda _, n: (p[:n], s[:n]),
        )
        inv = SimpleNamespace(model=model, threshold=0)
        np.testing.assert_array_equal(candidates(inv, None), p[:4])

    def test_repeated_role_predictions(self):
        c = np.array([[10, 10], [50, 15]])
        train = c + np.random.default_rng(42).normal(size=(30, 2, 2))
        predict = learn(train, c, 5, 7, steps=50)
        self.assertEqual(predict([[11, 13], [9, 10], [50, 16]]).tolist(), [0, 0, 1])

    def test_replay_preserves_missing_only_images(self):
        prior = {"good/0": [0, 0, 10], "logical_anomalies/0": [10, 5, 12]}
        old = {"images": {"good/0": [0, [], 1, {"learned": [0, 10]}]}}
        maps = {m: [0, 0 if m == "vacant" else 10] for m in METHODS}
        record = {"good/0": [0, 1, 0, 2, 2, maps]}
        self.assertEqual(replay(record, old, prior)["learned"], prior)
        record["good/0"][3] = 1
        with self.assertRaises(ValueError):
            replay(record, old, prior)

    def test_surface_selects_only_connected_center_pixels(self):
        from normal_parts.peak_surface import trace

        im = np.zeros((32, 32, 3), np.uint8)
        im[14:19, 14:19] = 255
        im[21:23, 16] = 255
        obj, disk = trace(im, [[16, 16]], 8, lambda x: x[:, :, 0] > 0)
        self.assertEqual(obj.sum(), 25)
        self.assertFalse(obj[21, 16])
        self.assertGreaterEqual(disk.sum(), 25)

    def test_surface_fallback_clips_at_edges(self):
        from normal_parts.peak_surface import trace

        im = np.zeros((32, 32, 3), np.uint8)
        obj, _ = trace(im, [[0, 0]], 8, lambda x: x[:, :, 0] > 0)
        self.assertTrue(obj[0, 0])
        self.assertFalse(obj[-1, -1])

    def test_capacity_needs_space_for_two_disks(self):
        from normal_parts.peak_capacity import can_share

        self.assertFalse(can_share([], 100))
        self.assertFalse(can_share([120, 180, 500], 100))
        self.assertTrue(can_share([110, 200, 300], 100))
