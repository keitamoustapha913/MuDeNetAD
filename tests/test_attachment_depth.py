import unittest
from unittest.mock import patch

import numpy as np
import torch

from attachment_depth import Depth, comparisons, extent, fit_ranker
from partner_outline import Partner


class DepthTest(unittest.TestCase):
    def test_strongest_region_and_absent_evidence(self):
        self.assertIsNone(extent(np.full(16, 0.5)))
        self.assertEqual(
            extent(np.array([0.95, 0.5, 0.5, 0.8, 0.8, 0.8, 0.5, 0.5])), (0.375, 0.75)
        )
        self.assertEqual(extent(np.array([0.5, 0.5, 0.9, 0.9])), (0.5, 1.0))

    def test_comparisons_swap_rows_within_the_same_picture(self):
        items = [(np.full((8, 8, 3), i, "B"), 20.0, i / 8) for i in range(8)]
        a, b = comparisons(items)
        np.testing.assert_array_equal(a[:, None], b[:, :1])
        np.testing.assert_array_equal(a[:, None], b[:, 1:2])
        with self.assertRaises(ValueError):
            comparisons(items[:2])

    def test_learning_finds_a_moved_internal_signal(self):
        rng = np.random.default_rng(42)

        def batch(start):
            result = []
            for _ in range(96):
                image = rng.integers(10, 30, (16, 16, 3), dtype="B")
                y = rng.integers(16)
                image[y, start : start + 5, 1] = 200
                result.append((image, 16.0, (y + 0.5) / 16))
            return result

        state = torch.get_rng_state()
        for start in (2, 9):
            rank = fit_ranker(batch(start), 42)
            self.assertEqual(extent(rank(batch(start))), (start / 16, (start + 5) / 16))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_opposite_directions_and_equal_center_control(self):
        base = Partner(0, 100, 100, 35, np.empty(0), None)
        dp = Depth(base, np.empty(0), (0.25, 0.75), lambda x: x, None)
        for side in [0, 1]:
            image = np.zeros((60, 120, 3), "B")
            image[20:25, 35:95, 2] = 220
            if side:
                image = image[:, ::-1]
            with (
                patch(
                    "attachment_depth.ends",
                    return_value=[(85 if side else 25, 10, 10, 40)],
                ),
                patch(
                    "attachment_depth.rectangles",
                    return_value=[((99 if side else 20, 30), (32, 40), 0)],
                ),
            ):
                opts = dp.options(image)
                tip = 25 if side else 94
                self.assertEqual(np.nonzero(opts["center"])[1].mean(), tip)
                self.assertEqual(
                    np.nonzero(opts["depth"])[1].mean(), tip + (8 if side else -8)
                )
