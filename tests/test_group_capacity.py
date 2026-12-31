import itertools
import unittest

import numpy as np

from group_capacity import evaluate, islands, oracle


class CapacityTests(unittest.TestCase):
    def test_best_ratio_matches_exhaustive_subsets(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            ids = rng.integers(0, 6, (10, 9))
            truth = rng.random(ids.shape) > 0.75
            scores = []
            for flags in itertools.product((False, True), repeat=6):
                selected = np.array(flags)[ids]
                scores.append(
                    200 * (selected & truth).sum() / (truth.sum() + selected.sum())
                )
            self.assertAlmostEqual(oracle(ids, truth), max(scores))

    def test_diagonal_patches_separate(self):
        ids = np.array([[0, 1], [1, 0]])
        regions = islands(ids)
        self.assertEqual(len(np.unique(regions)), 4)
        truth = np.zeros((8, 8), bool)
        truth[:4, :4] = True
        whole, pieces = evaluate(ids, truth)
        self.assertAlmostEqual(whole, 200 / 3)
        self.assertEqual(pieces, 100)

    def test_empty_annotation_is_invalid(self):
        with self.assertRaises(ValueError):
            oracle(np.zeros((2, 2), int), np.zeros((2, 2), bool))
