import unittest

import numpy as np

from normal_parts.sieve import choose, fit, normalize, predict, regions, score, training
from normal_parts.sieve_check import simulate
from normal_parts.sieve_results import verify


class SieveTest(unittest.TestCase):
    def test_components_by_mass(self):
        f = np.zeros((20, 20), "f")
        f[1:4, 1:4] = 2
        f[10, 10] = 7
        f[15, ::3] = 1
        opts = regions(f)
        self.assertEqual(len(opts), 5)
        self.assertEqual(opts[0][0][:2], [18, 2])
        self.assertEqual(opts[0][0][3:5], [9, 9])
        self.assertEqual(opts[1][0][0], 7)
        self.assertEqual(regions(-f), [])

    def test_selection(self):
        self.assertIsNone(choose([], 5))
        self.assertIsNone(choose([1, 5], 5))
        self.assertEqual(choose([1, 6], 5), 1)
        prior = np.ones((10, 10), bool)
        self.assertIs(predict(None, None, None, None, None, None, prior), prior)

    def test_simulation(self):
        im = np.full((120, 120, 3), 128, np.uint8)
        sub = np.zeros((30, 30), bool)
        sub[0, 0] = True
        for i in range(3):
            altered, t = simulate(im, sub, np.random.default_rng(42), i)
            self.assertTrue(t.any())
            self.assertFalse(t[80:].any())
            self.assertTrue((altered != im).any())
            self.assertTrue((im == 128).all())

    def test_no_test_masks_in_training(self):
        record = {
            "normal": [[[1.0] * 10]],
            "synthetic": [[8, [[[2.0] * 10, 2, 8], [[3.0] * 10, 1, 8]]]],
        }
        scale = normalize(record["normal"])
        pair = training(record, scale)
        self.assertEqual(pair[1].shape, (1, 10))
        model = fit([pair], 42)
        record["test"] = {"k": [4, [[[1.0] * 10, 4, 4]]]}
        other = fit([training(record, scale)], 42)
        for net in (model, other):
            self.assertEqual(score(net, [], scale).size, 0)
        np.testing.assert_array_equal(
            score(model, [[1.0] * 10], scale), score(other, [[1.0] * 10], scale)
        )

    def test_reject_invalid_overlap(self):
        group = [[1.0] * 10]
        record = {
            "normal": [group],
            "cal": [group],
            "synthetic": [[1, []]],
            "test": {"k": [1, [[group[0], 2, 2]]]},
        }
        with self.assertRaises(ValueError):
            verify({"p": {"k": [1, 0, 0]}}, {"p": record})

    def test_archive_coverage_and_ranks(self):
        from normal_parts.annulus_results import current, read
        from normal_parts.sieve_results import ARCHIVE, ceiling, verify

        records = read(ARCHIVE)
        self.assertEqual(set(records), {"42", "7"})
        for seed, data in records.items():
            rows = current(seed)
            verify(rows, data)
            self.assertEqual(sum(len(d["synthetic"]) for d in data.values()), 445)
            first = {n: hit for n, total, hit, *_ in ceiling(rows, data, 1)}
            five = {n: hit for n, total, hit, *_ in ceiling(rows, data, 5)}
            self.assertEqual(sum(first.values()), 7 if seed == "42" else 6)
            self.assertEqual(sum(five.values()), 17 if seed == "42" else 16)
            self.assertTrue(all(first[n] <= five[n] for n in first))
