import unittest

import numpy as np
import torch

from masked_exchange import intervention, measurement, outside
from masked_exchange_audit import summarize
from masked_pool import MaskedPool


class ExchangeTests(unittest.TestCase):
    def test_outside_masks_group_and_neighbors(self):
        target = np.zeros((8, 8), bool)
        target[3, 3] = True
        self.assertEqual(outside(target, 2).sum(), 39)
        np.testing.assert_array_equal(outside(target, 0), ~target)

    def test_zero_prediction_cannot_detect_permutation(self):
        data = np.random.default_rng(7).normal(size=(7, 8, 8, 2)).astype("f")
        net = MaskedPool.fit(data, 42, steps=0)
        with torch.no_grad():
            for parameter in net.decoder.parameters():
                parameter.zero_()
        rows = intervention(net, data, 0)
        for row in rows.values():
            np.testing.assert_array_equal(row["baseline"], row["genuine"])
            np.testing.assert_array_equal(np.roll(row["genuine"], 1), row["exchange"])
        stats = measurement(rows, rows)
        summary = summarize(np.bincount(net.groups().ravel(), minlength=8), stats, 7, 0)
        self.assertAlmostEqual(summary["vs_shuffle"], 0, places=4)
        self.assertEqual(summary["normal"], 0)
        self.assertEqual(summary["exchanged"], 0)
