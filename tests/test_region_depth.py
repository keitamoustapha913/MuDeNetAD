import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import region_depth as model
from normal_parts.region_depth_results import compare


class RegionDepthTests(unittest.TestCase):
    def test_outside_crop_is_background(self):
        z = model.depth(np.ones((21, 21)), 0)
        self.assertEqual(z[0, 10], 1)
        self.assertEqual(z[10, 10], 11)
        self.assertIsNone(model.levels([np.zeros((20, 20))]))

    def test_estimated_depth_tracks_scale(self):
        def limit(n):
            z = np.ones((n, n))
            z[0] = -1
            z[: n // 2] = 2
            return model.levels([z])[0][1]

        self.assertGreater(limit(80), limit(40))

    def test_disagreeing_density_models(self):
        fields = np.zeros((2, 2, 2, 10, 10))
        fields[0, 0, 0, 4, 4] = 2
        fields[0, 1, 1, 4, 4] = 2
        fields[1, 0, :, 4, 4] = 2
        mask = np.ones((30, 30), bool)
        params = mask, lambda _: fields, np.ones((2, 2, 2)), None
        with patch.object(model, "learn", return_value=params):
            first = model.inspector(None, 42)
            second = model.inspector(None, 7)
        self.assertFalse(first(None, ~mask).any())
        self.assertEqual(second(None, ~mask).sum(), 9)
        self.assertIs(second(None, mask), mask)

    def test_replay_replaces_instead_of_stacking(self):
        original = {
            "limits": [1, 1],
            "test": {"x": [[2, 2, 2], [[10, 2, 5], [10, 3, 7]]]},
        }
        area = [10, 4, 8]
        record = {
            "limits": np.ones((2, 2, 2)),
            "levels": np.zeros((2, 2, 2)),
            "test": {"x": [[[2, 0], [0, 0]], [[area, None, area], [None] * 3]]},
        }

        def replay(seed, old):
            return compare({"x": (10, [old])}, original, record, seed)["x"][1]

        self.assertEqual(replay(42, [0, 0]), [[0, 0], [3, 7], [4, 8], [0, 0], [4, 8]])
        self.assertEqual(replay(7, [0, 0])[-1], [0, 0])
        self.assertEqual(replay(42, [0, 1]), [[0, 1]] * 5)
        record["test"]["x"][1][0][2] = None
        with self.assertRaises(ValueError):
            replay(42, [0, 0])
