import unittest

import numpy as np

from fine_ranking import ranking


class FineRankingTests(unittest.TestCase):
    def test_equal_scores_cannot_split_a_tie(self):
        field = np.ones((1, 2))
        truth = np.array([[False, True]])
        value, hit = ranking(field, truth, 1)
        self.assertAlmostEqual(value, 200 / 3)
        self.assertEqual(hit, 0)

    def test_full_pixel_sweep_matches_ranked_tiles(self):
        rng = np.random.default_rng(42)
        for width in [1, 3]:
            for _ in range(10):
                truth = rng.random((8, 13)) < 0.25
                field = rng.integers(
                    -2, 3, (int(np.ceil(8 / width)), int(np.ceil(13 / width)))
                ).astype("f")
                dense = field.repeat(width, 0).repeat(width, 1)[:8, :13]
                scores = []
                for cutoff in np.unique(field):
                    pred = dense >= cutoff
                    scores.append(
                        200 * (truth & pred).sum() / (truth.sum() + pred.sum())
                    )
                self.assertAlmostEqual(ranking(field, truth, width)[0], max(scores))

    def test_partial_corner_is_one_pixel(self):
        x = np.zeros((2, 2))
        x[-1, -1] = 1
        truth = np.zeros((4, 4), bool)
        truth[-1, -1] = True
        self.assertEqual(ranking(x, truth), (100.0, 1))
        with self.assertRaises(ValueError):
            ranking(x, truth[:3])
