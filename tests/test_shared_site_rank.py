import unittest

import numpy as np
import torch

from normal_parts.shared_site_rank import ends, exchange, train
from normal_parts.shared_site_rank_report import overlap_rank


class RankTest(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((20, 20), bool)
        self.region[8:12, 1:6] = True
        self.region |= self.region[::-1, ::-1].copy()
        self.gray = np.zeros_like(self.region, "B")
        self.gray[:, :10] = 128

    def test_end_samples_split_by_horizontal_position(self):
        pair = ends(self.region, [(None, self.gray, None)])
        self.assertEqual(pair.shape, (1, 2, 2, 20))
        self.assertTrue((pair[0, 0, 0] == 1).all())
        self.assertTrue((pair[0, 1, 0] == 0).all())

    def test_turn_swaps_corresponding_samples(self):
        gray = np.arange(400).reshape(20, 20)
        pair = ends(self.region, [(None, gray, None), (None, gray[::-1, ::-1], None)])
        torch.testing.assert_close(pair[0], pair[1].flip(0))
        self.region[0, 0] = True
        with self.assertRaises(ValueError):
            ends(self.region, [(None, gray, None)])

    def test_donor_changes_selected_samples_only(self):
        bank = torch.arange(16).reshape(2, 2, 2, 2)
        donor = torch.tensor([1, 0])
        side = torch.tensor([0, 1])
        mask = torch.tensor([[True, False], [False, True]])
        result = exchange(bank, donor, side, mask)
        torch.testing.assert_close(result[0, :, 0], bank[1, 1, :, 0])
        torch.testing.assert_close(result[0, :, 1], bank[0, 1, :, 1])
        torch.testing.assert_close(result[1, :, 0], bank[1, 0, :, 0])
        torch.testing.assert_close(result[1, :, 1], bank[0, 0, :, 1])

    def test_first_overlap_is_one_based_and_stable(self):
        scores = np.array([0.2, 0.7, 0.7, 0.3])
        self.assertEqual(overlap_rank(scores, np.array([2, 0, 1, 5])), 2)
        self.assertEqual(overlap_rank(scores, np.zeros(4)), 0)
        self.assertEqual(overlap_rank(np.array([]), np.array([])), 0)

    def test_repeat(self):
        data = [(None, self.gray, None)] * 3
        a, b = [train((None, self.region, None), data, 42, steps=2) for _ in range(2)]
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(x, y)
