import unittest

import numpy as np

from normal_parts.canopy import bank, calibrate, describe, rank, select
from normal_parts.canopy_results import replay


class CanopyTest(unittest.TestCase):
    def test_self_exclusion(self):
        images = [np.full((33, 27, 3), v, np.uint8) for v in (10, 30, 50)]
        rows, loc = bank(iter(images))
        self.assertEqual(rows.shape, (3072, 50))
        self.assertEqual(loc.shape, (63, 20))
        self.assertTrue(np.all(loc[:, 0] == 30))
        np.testing.assert_allclose(loc[:, 10], np.std([10, 30, 50]), rtol=1e-6)
        for i, (mu, sd) in enumerate(((40, 10), (30, 20), (20, 10))):
            a = rows[i * 1024 : (i + 1) * 1024]
            self.assertTrue(np.all(a[:, 30] == mu))
            self.assertTrue(np.all(a[:, 40] == sd))
        with self.assertRaises(ValueError):
            bank(images[:1])

    def test_grid_covers_last_sample(self):
        im = np.zeros((65, 61, 3), np.uint8)
        im[-1, -1] = 255
        x = describe(im)
        self.assertEqual(x.shape, (17, 16, 30))
        self.assertGreater(x[-1, -1, 0], 0)
        self.assertEqual(x[0, 0, 0], 0)

    def test_different_signals(self):
        cut = calibrate([[[1, 1, 1, 1, 1]], []])
        values = [[9, 1, 1, 5, 1], [3, 2, 2, 6, 2]]
        self.assertEqual(rank(values, cut, "mass"), (0, 9))
        self.assertEqual(select(values, cut), 1)
        self.assertIsNone(select(values, cut, margin=2))
        self.assertIsNone(select([], cut))
        with self.assertRaises(ValueError):
            calibrate([[]])
        with self.assertRaises(ValueError):
            calibrate([[[1, 1, 1, np.nan, 1]]])

    def test_replay_preserves_prior_and_uses_no_overlap_to_rank(self):
        opts = [[[9, 1, 1, 5, 1], 10, 10], [[3, 2, 2, 6, 2], 0, 6]]
        data = {"a": {"cal": [[[1] * 5]], "images": {"x": [10, opts], "y": [10, opts]}}}
        rows = {"a": {"x": [10, 0, 0], "y": [10, 1, 2]}}
        self.assertEqual(replay(rows, data)["a"], {"x": [10, 0, 6], "y": [10, 1, 2]})
        self.assertEqual(rows["a"]["x"], [10, 0, 0])
        opts[1][1] = 11
        with self.assertRaises(ValueError):
            replay(rows, data)

    def test_budget(self):
        from normal_parts.canopy import allocate

        self.assertEqual(allocate("abcde", "12345"), list("abc12"))
        self.assertEqual(allocate("a", "12345"), list("a1234"))
        self.assertEqual(allocate("abcde", "1"), list("abcd1"))
        self.assertEqual(allocate("a", "1"), list("a1"))
        with self.assertRaises(ValueError):
            allocate([], [], 6)

    def test_mask_budget_uses_same_grid(self):
        from unittest.mock import patch

        from normal_parts.annulus import bands
        from normal_parts.canopy import candidate_masks

        im = np.random.default_rng(42).integers(0, 256, (83, 101, 3), dtype=np.uint8)
        grid = describe(im)
        sub = np.zeros(grid.shape[:2], bool)
        sub[1:10, 2:7] = True
        np.testing.assert_array_equal(grid[sub], bands(im, sub))
        first = np.zeros_like(sub)
        first[3, 3] = True
        second = np.zeros_like(sub)
        second[12, 12] = True
        with (
            patch("normal_parts.sieve.describe", return_value=[([], first)]),
            patch("normal_parts.canopy.propose", return_value=[([], second)]),
        ):
            a, b = candidate_masks(im, None, sub, None, None)
            self.assertTrue(a[12, 12])
            self.assertTrue(b[48, 48])
            self.assertFalse((a & b).any())

    def test_two_run_comparison(self):
        from normal_parts.canopy_results import ARCHIVE, FOCUSED, before, budgets, read

        archive = read(ARCHIVE)
        focus = read(FOCUSED)
        self.assertEqual(set(archive), {"42", "7"})
        for seed, record in archive.items():
            rows = before(seed)
            actual = dict(budgets(rows, focus[seed], record["spatial"]))
            expected = [49, 21, 11, 4] if seed == "42" else [50, 19, 10, 5]
            np.testing.assert_array_equal(actual[3], expected)
            self.assertGreater(actual[3][1], actual[0][1])
            self.assertEqual(replay(rows, record["plain"]), rows)

    def test_stable_descriptors(self):
        from unittest.mock import patch

        from normal_parts.canopy import bank

        rng = np.random.default_rng(42)
        images = [rng.integers(0, 256, (123, 219, 3), dtype=np.uint8) for _ in range(3)]
        with patch("normal_parts.annulus.cv.magnitude", side_effect=AssertionError):
            a, x = bank(images, stable=True)
            b, y = bank((im.copy() for im in images), stable=True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(x, y)
