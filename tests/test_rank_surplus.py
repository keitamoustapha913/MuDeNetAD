import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.rank_surplus import aligned
from normal_parts.rank_surplus_results import compare


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.prior = {"x": [10, 0, 0], "y": [10, 6, 9]}
        self.base = {
            "axis": {},
            "images": {"x": [10, {}], "y": [10, {"short": [6, 9]}]},
        }
        self.scores = {"verified": 3.0, "raw": 1.0}
        self.record = {
            "limits": {"verified": 2.0, "raw": 2.0},
            "images": {
                "x": [10, self.scores, {"verified": [8, 12], "verified_core": [7, 9]}]
            },
        }

    def test_live_priority(self):
        from normal_parts.dual_inventory import select

        for expected, active in (
            ("surplus", {"surplus", "axis"}),
            ("short", {"short", "surplus"}),
            ("restore", {"restore", "surplus"}),
        ):
            self.assertEqual(select(active, True), expected)

    def test_preserve_shortage(self):
        rows = compare(self.prior, self.base, self.record)
        self.assertEqual(rows["verified"], {"x": [10, 8, 12], "y": [10, 6, 9]})
        self.assertEqual(rows["raw"], self.prior)
        self.assertEqual(compare(self.prior, None, None)["verified"], self.prior)

    def test_reject_inconsistent_reports(self):
        for bad in (
            {"verified_strict": [1, 2]},
            {"verified": [9, 7]},
            {"raw": [1, 1]},
            {"verified": [1, 2], "verified_core": [1, 3]},
        ):
            self.record["images"]["x"][2] = bad
            with self.assertRaises(ValueError):
                compare(self.prior, self.base, self.record)
        self.record["images"].clear()
        with self.assertRaises(ValueError):
            compare(self.prior, self.base, self.record)

    def test_pair_batch_keeps_all_three_candidates(self):
        rank = SimpleNamespace(observe=lambda im, p, r, e: (p, p * 2))
        axis = SimpleNamespace(rank=rank, pose=SimpleNamespace(radius=1), bounds=[3])
        row = np.arange(9).reshape(3, 3)
        views, grid = aligned(axis, None, row)
        np.testing.assert_array_equal(views, row)
        np.testing.assert_array_equal(grid, 2 * row)

    def test_three_endpoints_use_pair_network_without_extra_vote(self):
        from unittest.mock import patch

        import torch

        from normal_parts.rank_surplus import RankSurplus

        def endpoint(batch):
            result = torch.full((len(batch), 1, 1, 106), -1.0)
            for i, size in enumerate([54, 80, 54, 54]):
                result[i, :, :, :size] = 1
            return result

        axis = SimpleNamespace(
            pose=SimpleNamespace(radius=3),
            endpoint=endpoint,
            expected=np.array([54, 80]),
            tolerance=6,
        )
        model = RankSurplus(
            axis, None, np.ones((2, 49, 106), "uint8"), {"raw": 3.0, "verified": 0.0}
        )
        views = np.zeros((3, 49, 106), "uint8")
        y, x = np.mgrid[:49, :106]
        grid = np.stack([np.stack([x, y + i * 60], -1) for i in range(3)]).astype("f")
        with (
            patch("normal_parts.rank_surplus.scores", return_value=np.ones(3)),
            patch("normal_parts.rank_surplus.aligned", return_value=(views, grid)),
        ):
            masks, _ = model.inspect(np.zeros((180, 106, 3), "uint8"), np.zeros((3, 3)))
        self.assertEqual(
            set(masks), {"verified", "verified_core", "verified_strict", "combined"}
        )
        np.testing.assert_array_equal(
            masks["verified_core"][[20, 80, 140], 50], [True, False, True]
        )
