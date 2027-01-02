import unittest

import numpy as np
import torch
from torch import nn

from normal_parts.shared_site_shuffle import fit, overlap, scores, scramble, select


class ShuffleTest(unittest.TestCase):
    def test_scramble_preserves_columns_and_empty_margins(self):
        x = torch.zeros(4, 8, 12)
        x[:, :, 2:9] = torch.arange(1, 8)
        x[:, :, 4] = 0
        y = scramble(x)
        torch.testing.assert_close(x.sort(2).values, y.sort(2).values)
        self.assertTrue(torch.equal(x == 0, y == 0))
        self.assertFalse(torch.equal(x, y))

    def test_pairing_preserves_shape_and_range(self):
        x = torch.zeros(3, 16, 16)
        x[:, 6:10, 3:13] = 1
        pair = overlap(x)
        self.assertEqual(pair.shape, x.shape)
        self.assertTrue(torch.isfinite(pair).all())
        self.assertGreaterEqual(pair.min(), 0)
        self.assertLessEqual(pair.max(), 1.00001)

    def test_fit_reproducible_and_orientation_independent(self):
        x = torch.rand(6, 8, 8)
        model = fit(x, 42, steps=2, paired=True)
        other = fit(x, 42, steps=2, paired=True)
        np.testing.assert_allclose(
            scores(model, x)["network"], scores(other, x.flip((1, 2)))["network"]
        )

    def test_count_requires_all_surplus_objects_explained(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(4, 1, bias=False))
        nn.init.ones_(model[-1].weight)
        items = torch.zeros(3, 2, 2)
        items[1] = 1
        labels = np.array([[0, 1], [2, 3]])
        args = (
            (items, labels, np.arange(1, 4)),
            (model, torch.zeros(2, 2)),
            {"network": 1},
            labels.shape,
        )
        one = select(*args, 2)
        two = select(*args, 1)
        np.testing.assert_array_equal(one["network_count"], labels == 2)
        np.testing.assert_array_equal(two["network"], labels == 2)
        self.assertFalse(two["network_count"].any())

    def test_no_surplus_keeps_masks_empty(self):
        masks = select(None, None, {"network": 0, "average": 0}, (3, 4), 3)
        self.assertEqual(len(masks), 4)
        self.assertFalse(any(m.any() for m in masks.values()))
