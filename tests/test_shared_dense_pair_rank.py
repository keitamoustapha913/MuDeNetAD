import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_dense_pair_rank as pair


class PairRankTests(unittest.TestCase):
    def test_separate_calibration_and_strict_boundary(self):
        margin = np.array([[8, 6], [-1, -3], [6, 9], [-2, -2], [7, 9], [10, -10]])
        np.testing.assert_array_equal(pair.duplicate(margin, 2), [0, 0, 0, -1, 1, 0])

    def test_rank_ignores_test_distribution_and_respects_order(self):
        x = np.zeros((10, 2, 16), dtype=float)
        x[:, :, :5] = 1
        x[:, 1, 5:14] = 1
        x[::2] = x[::2, ::-1]
        a = pair.rank(x, 8, 7)
        x[-1] = 0
        b = pair.rank(x, 8, 7)
        np.testing.assert_allclose(a[:-1], b[:-1])
        np.testing.assert_array_equal(a[0] > 0, [True, False])
        np.testing.assert_allclose(a[0], a[1, ::-1])

    def test_only_confirmed_heads_and_empty_masks_qualify(self):
        profiles = np.zeros((6, 2, 46))
        angles = np.zeros((6, 2))
        rows = np.ones((6, 3, 7))
        rows[:, :, 3:5] = 30
        rows[:, :, -1] = 14
        rows[:2, 1, 2] = -1
        rows[3, 1, 0] = -1
        prior = [np.zeros((220, 320), bool) for _ in range(4)]
        prior[2][0, 0] = True
        rank = np.full((6, 2), -2.0)
        rank[:2, 1] = 1
        rank[5] = 2
        with patch.object(pair, "rank", return_value=rank):
            outputs = dict(
                pair.compare(
                    profiles,
                    angles,
                    rows,
                    np.arange(0, 92, 2),
                    np.array([57, 83]),
                    14,
                    1,
                    2,
                    prior,
                    42,
                )
            )
        self.assertTrue(outputs["both"][0].any())
        self.assertFalse(prior[0].any())
        for i in [1, 2, 3]:
            self.assertIs(outputs["both"][i], prior[i])
        self.assertTrue(outputs["direct"][3].any())
