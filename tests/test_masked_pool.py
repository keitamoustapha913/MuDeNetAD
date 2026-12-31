import unittest

import numpy as np
import torch

from masked_pool import MaskedPool, folds, maps


class PoolTests(unittest.TestCase):
    def test_mask_excludes_all_hidden_values(self):
        net = MaskedPool(60, 4)
        visible = folds(6, 10, 3) == 0
        data = torch.randn(5, 60, 4)
        before = net(data, visible)
        data[:, ~visible] += 100
        torch.testing.assert_close(net(data, visible), before)
        data[:, visible] += 2
        self.assertFalse(torch.allclose(net(data, visible), before))

    def test_reconstruction_never_copies_query(self):
        data = np.random.default_rng(42).normal(size=(6, 9, 10, 2)).astype("f")
        net = MaskedPool.fit(data, 42, steps=4)
        _, pred = net.reconstruct(data)
        data[:, 2, 3] += 99
        _, after = net.reconstruct(data)
        np.testing.assert_array_equal(pred[:, 23], after[:, 23])
        self.assertEqual(net.groups().shape, (9, 10))

    def test_random_weights_stay_fixed(self):
        data = np.random.default_rng(42).normal(size=(6, 9, 10, 2)).astype("f")
        initial = MaskedPool.fit(data, 42, steps=0)
        fixed = MaskedPool.fit(data, 42, steps=3, learned=False)
        torch.testing.assert_close(initial.collect, fixed.collect)
        torch.testing.assert_close(initial.broadcast, fixed.broadcast)
        self.assertFalse(
            torch.equal(initial.decoder[0].weight, fixed.decoder[0].weight)
        )

    def test_group_alarm_uses_only_validation_cutoff(self):
        valid = np.ones((5, 10, 10), "f")
        labels = np.zeros((10, 10), int)
        labels[:, 5:] = 1
        query = valid[:2].copy()
        query[1, :, 8:] = 3
        out = maps(valid, query, labels)
        self.assertFalse(out["union"][0].any())
        np.testing.assert_array_equal(out["group"][1], labels == 1)
        np.testing.assert_array_equal(out["union"], out["group"] | out["dense"])
