import unittest

import numpy as np
import torch

from normal_parts.length_recovery import learn, missing, observed, position_reference
from normal_parts.length_recovery_results import compare


class TestLengthRecovery(unittest.TestCase):
    def test_multiple_hidden_copies(self):
        for seed in (42, 7):
            state = torch.get_rng_state()
            net, n, stable = learn(
                [[0, 1, 1, 2], [2, 1, 0, 1]] * 30 + [[0, 1]], 3, seed
            )
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual((n, stable), (4, 60))
            for seen in ([0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 2, 1]):
                np.testing.assert_allclose(
                    missing(net, seen), np.array([1, 2, 1]) - seen, atol=0.2
                )

    def test_context_disambiguates_inventory(self):
        net, _, _ = learn([[0, 1, 1], [2, 3, 3]] * 40, 4, 42)
        np.testing.assert_allclose(missing(net, [1, 0, 0, 0]), [0, 2, 0, 0], atol=0.25)
        np.testing.assert_allclose(missing(net, [0, 0, 1, 0]), [0, 0, 0, 2], atol=0.25)

    def test_inconsistent_counts(self):
        self.assertIsNone(learn([[0], [0, 1], [0, 1, 2]] * 20, 3, 42))
        self.assertIsNone(learn([], 3, 42))

    def test_position_and_fragment_exclusions(self):
        sizes = np.array([80, 120, 160])

        def rows(x):
            return np.array(
                [
                    [size, 15, x + offset, 100, 0, t]
                    for size, offset in ((80, 0), (120, 80), (160, 160))
                    for t in (64, 96, 128)
                ]
            )

        ref = position_reference([rows(x) for x in range(90, 111)], sizes)
        r = rows(100)
        np.testing.assert_array_equal(observed(r, sizes, 16, [], ref), [1, 1, 1])
        np.testing.assert_array_equal(
            observed(r, sizes, 16, [[180, 100]], ref), [1, 0, 1]
        )
        np.testing.assert_array_equal(
            observed(rows(500), sizes, 16, [], ref), [0, 0, 0]
        )

    def test_replaces_old_fragment_only(self):
        base = {"a": (7, [[0, 0]]), "b": (7, [[3, 4]])}
        previous = {"a": (7, [[1, 2]]), "b": (7, [[3, 4]])}
        fit = {
            "count": 4,
            "stable": 19,
            "limit": 1,
            "images": {
                k: [2, 7, [[1, 5], [6, 7], [7, 7]], [1, 0, 0], [0, 2, 1]] for k in base
            },
        }
        record = {"sizes": [80, 120, 160], "width": 20, "total": 20, "42": fit}
        rows = compare(base, previous, record, 42)
        self.assertEqual(rows["a"][1], [[1, 2], [1, 5], [6, 7], [7, 7]])
        self.assertEqual(rows["b"][1], [[3, 4]] * 4)
        fit["images"]["a"][4][2] = np.nan
        with self.assertRaises(ValueError):
            compare(base, previous, record, 42)
