import unittest

import numpy as np
import torch

from normal_parts import rough_refinement as refine
from normal_parts.rough_refinement_results import compare, paired_interval, simulation


class RefinementTests(unittest.TestCase):
    def test_equal_scores_and_sparse_support(self):
        old = np.array([[False, True], [True, False]])
        out = refine.preserve(np.ones((2, 2)), old)
        np.testing.assert_array_equal(out, [[True, True], [False, False]])
        self.assertIs(refine.preserve(np.zeros((2, 2)), old), old)

    def test_reposition_within_crop(self):
        class Bright(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]

        image = np.zeros((140, 140, 3), "B")
        image[60:70, 65:75] = 255
        mask = np.zeros(image.shape[:2], bool)
        mask[54:64, 60:70] = True
        moved = refine.refine([Bright()], image, mask)
        self.assertEqual(moved.sum(), mask.sum())
        self.assertGreater(moved[60:70, 65:75].sum(), mask[60:70, 65:75].sum())
        mask[0, 0] = mask[-1, -1] = True
        self.assertIs(refine.refine([], image, mask), mask)
        mask[:] = False
        self.assertIs(refine.refine([], image, mask), mask)

    def test_synthetic_counts(self):
        rows = [[[10, 2, 10], [10, 8, 10]]]
        self.assertEqual(simulation(rows), (1, [20, 80]))
        self.assertEqual(paired_interval(rows * 8), [60, 60])
        with self.assertRaises(ValueError):
            paired_interval(rows)
        rows[0][1][2] = 12
        with self.assertRaises(ValueError):
            simulation(rows)

    def test_replay_verifies_inputs_and_area(self):
        record = {"test": {"x": [None, [[None, None, [8, 2, 4]], [None] * 3]]}}
        test = {"x": [[[8, 2, 4], [8, 3, 4], [8, 4, 4], [8, 1, 4]], None]}

        def replay(old, seed=42):
            return compare(
                {"x": (8, [old, [2, 4] if seed == 42 and old == [0, 0] else old])},
                record,
                test,
                seed,
            )["x"][1]

        self.assertEqual(replay([0, 0]), [[2, 4], [3, 4], [4, 4], [1, 4]])
        self.assertEqual(replay([0, 0], 7), [[0, 0]] * 4)
        self.assertEqual(replay([1, 1]), [[1, 1]] * 4)
        test["x"][0][1][-1] = 5
        with self.assertRaises(ValueError):
            replay([0, 0])
        test["x"][0][0][1] = 3
        with self.assertRaisesRegex(ValueError, "original"):
            replay([0, 0])
