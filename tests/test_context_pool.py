import unittest

import numpy as np
import torch

from normal_parts.context_pool import NAMES, Quality, proposal, statistics
from normal_parts.context_pool_results import check_scores, measure


class PoolTest(unittest.TestCase):
    def test_scattered_peaks_have_lower_local_mean(self):
        grids = np.zeros((2, 16, 16), "f")
        grids[0, :3, :3] = 1
        grids[1, :9:3, :9:3] = 1
        features = statistics(grids)
        self.assertEqual(features[0, 1], 1)
        self.assertLess(features[1, 1], 0.2)
        torch.testing.assert_close(features[0, 4:], features[1, 4:])

    def test_control_ignores_location(self):
        rng = np.random.default_rng(42)
        grids = rng.normal(size=(24, 16, 16)).astype("f")
        x = statistics(grids)
        y = torch.linspace(0, 1, len(x))
        model = Quality.fit(x, y, 7, ordered=False, steps=10)
        altered = x.clone()
        altered[:, 1:4] = 100
        torch.testing.assert_close(model.score(x), model.score(altered))
        torch.testing.assert_close(
            model.score(x), Quality.fit(x, y, 7, ordered=False, steps=10).score(x)
        )

    def test_half_height_is_strict(self):
        grid = np.array([[0, 1], [2, 1]], "f")
        np.testing.assert_array_equal(proposal(grid, (2, 2)), grid == 2)

    def test_window_bound_and_peak(self):
        n = len(NAMES)
        check_scores([1] * n, 1)
        for scores in ([1, 2] + [1] * (n - 2), [1] * (n - 1) + [np.nan], [2] * n):
            with self.assertRaises(ValueError):
                check_scores(scores, 1)

    def test_rejection_counts_useful_masks_as_misses(self):
        row = {
            "validation": [[2], [3]],
            "images": {
                "good/0": [0, 0, 5, [3]],
                "logical_anomalies/0": [4, 2, 4, [3]],
                "logical_anomalies/1": [4, 4, 4, [4]],
                "structural_anomalies/0": [1, 1, 1, [2]],
            },
            "stress": {"a": [2, 1, 2, [4]]},
        }
        result = measure(row, 0)
        self.assertEqual(result["lost_half"], 1)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["metrics"]["logical_anomalies"]["mean"], 50)
        self.assertEqual(result["metrics"]["clean"], 0)

    def test_rank_pool_prefers_informative_scale(self):
        from normal_parts.context_pool import RankPool

        clean = torch.arange(10, dtype=torch.float32)[:, None].repeat(1, 8)
        altered = clean.clone()
        altered[:, 2] += 10
        x = torch.cat([clean, altered])
        y = torch.cat([torch.zeros(10), torch.ones(10)])
        model = RankPool.fit(x, y, 10)
        self.assertGreater(model.weights[2], 0.9)
        self.assertTrue((model.score(altered) > model.score(clean)).all())
        control = RankPool.fit(x, y, 10, ordered=False, steps=10)
        torch.testing.assert_close(control.score(altered), control.score(clean))
        with self.assertRaises(ValueError):
            RankPool.fit(x, y, 11)

    def test_rank_pool_is_monotone(self):
        from normal_parts.context_pool import RankPool

        x = torch.rand(18, 8)
        y = torch.linspace(0, 1, 18)
        y[:5] = 0
        model = RankPool.fit(x, y, 5, steps=3)
        self.assertTrue((model.score(x + 0.01) >= model.score(x)).all())
