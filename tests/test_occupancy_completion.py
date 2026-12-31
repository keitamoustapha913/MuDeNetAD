import unittest

import numpy as np
import torch

from occupancy_completion import (
    Completion,
    calibrate,
    discrepancy,
    inventory,
    partition,
    zones,
)
from occupancy_control import examples, exchange


class OccupancyTests(unittest.TestCase):
    def test_disjoint_irregular_bins_and_mass(self):
        labels = zones((17, 23), 8)
        x = np.random.default_rng(42).random((3, 17, 23, 4)).astype("f")
        x /= x.sum(-1, keepdims=True)
        a = inventory(x, labels)
        np.testing.assert_allclose(a.sum(2), 1, atol=1e-6)
        for i in range(64):
            np.testing.assert_allclose(a[:, i], x[:, labels == i].mean(1), atol=1e-6)
        with self.assertRaises(ValueError):
            zones((3, 4), 8)

    def test_hidden_values_cannot_influence_their_own_prediction(self):
        x = np.random.default_rng(42).random((7, 64, 3)).astype("f")
        x /= x.sum(-1, keepdims=True)
        net = Completion.fit(x, 7, steps=4)
        for width in [1, 2]:
            a = net.predict(x, width)
            changed = x.copy()
            changed[:, 23] = [1, 0, 0]
            b = net.predict(changed, width)
            np.testing.assert_array_equal(a[:, 23], b[:, 23])
            np.testing.assert_allclose(a.sum(-1), 1, atol=1e-6)
            self.assertTrue((a >= 0).all())
            self.assertEqual(len(torch.unique(partition(8, width))), 4)

    def test_error_and_cutoffs(self):
        observed = np.array([0.25, 0.25, 0.5])
        expected = np.array([0.0, 0.625, 0.375])
        self.assertAlmostEqual(discrepancy(observed, expected), 0.375)
        errors = np.random.default_rng(42).random((20, 64))
        self.assertTrue((calibrate(errors) + 1e-10 >= errors.max(0)).all())

    def test_synthetic_exchange_changes_quantity_preserving_marginals(self):
        data = examples(90, 123)
        altered = exchange(data)

        def totals(a):
            return (a[..., 0] > 0.6).sum((1, 2))

        np.testing.assert_array_equal(totals(data), 4)
        self.assertTrue((totals(altered) != 4).all())
        np.testing.assert_array_equal(
            np.roll(data[:, 24:28, 24:28], 1, axis=0), altered[:, 24:28, 24:28]
        )
