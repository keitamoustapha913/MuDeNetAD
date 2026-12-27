import unittest

import numpy as np

from normal_parts.habitat import calibrate, candidates, descriptor, partition
from normal_parts.habitat_results import replay


class HabitatTests(unittest.TestCase):
    def test_equal_appearance_at_disconnected_positions(self):
        stats = np.zeros((8, 13, 2), "f")
        stats[2:4, 3:5] = [10, 2]
        stats[6:, 9:] = [10, 2]
        ids = partition(stats)
        self.assertEqual(len(np.unique(ids)), 2)
        self.assertEqual(ids[2, 3], ids[7, 12])
        self.assertNotEqual(ids[0, 0], ids[2, 3])
        np.testing.assert_array_equal(ids, partition(stats[::-1])[::-1])

    def test_constant_surface_has_one_region(self):
        im = np.full((57, 77, 3), 120, "B")
        ft = descriptor(im)
        self.assertEqual(ft.shape, (15, 20, 24))
        self.assertFalse(partition(ft).any())

    def test_local_calibration_selects_unusual_region(self):
        labels = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        cut = calibrate(
            [
                np.float32([[4, 8, -2, 1], [0, 0, 1, 0]]),
                np.float32([[9, 0, 2, 0], [0, 0, -1, -1]]),
            ],
            labels,
        )
        np.testing.assert_array_equal(cut, [9, 2])
        f = np.float32([[8, -1, -1, 5], [-1, -1, -1, -1]])
        (global_score, a), (local_score, b) = candidates(f, labels, cut)
        self.assertLess(global_score, 1)
        self.assertEqual(local_score, 2.5)
        self.assertTrue(a[0, 0] and b[0, 3])
        self.assertFalse((a & b).any())

    def test_replay_compares_against_prior_and_zero(self):
        rows = {"a": {"x": [8, 0, 0], "y": [8, 1, 2]}}
        proposal = [8, [[0.8, []], [2, [[2, 2], [3, 4], [4, 6]]]]]
        data = {
            "a": {
                "sizes": [1, 2],
                "limits": [2, 1],
                "images": {"x": proposal, "y": proposal},
            }
        }
        out = replay(rows, data)
        self.assertEqual(out["a"], {"x": [8, 3, 4], "y": [8, 1, 2]})
        self.assertEqual(replay(rows, data, "global"), rows)
        self.assertEqual(replay(rows, data, "global", alone=True)["a"]["y"], [8, 0, 0])
        proposal[-1][1][1].pop()
        with self.assertRaises(ValueError):
            replay(rows, data)


class FocusedTests(unittest.TestCase):
    def test_focus_prefers_temporal_change_on_smooth_areas(self):
        from normal_parts.habitat import focus

        labels = np.array([[0, 0], [1, 1]])
        mu = np.zeros((2, 2, 24))
        mu[0, :, 3:6] = 20
        sd = np.ones_like(mu) * 5
        sub, weights = focus(labels, mu, sd)
        self.assertGreater(weights[1], weights[0])
        np.testing.assert_array_equal(sub, labels == 1)

    def test_mass_needs_support(self):
        from normal_parts.habitat import Focused, select_focus

        cut = [10, 20, 100]
        self.assertIsNone(select_focus([9, 18, 150], cut))
        self.assertIsNone(select_focus([15, 23, 100], cut))
        self.assertEqual(select_focus([9.1, 10, 101], cut), 2)
        self.assertEqual(select_focus([7, 21, 101], cut), 2)
        prior = np.eye(10, dtype=bool)
        self.assertIs(Focused().predict(None, prior), prior)

    def test_shared_and_focused_train_on_same_grid(self):
        from normal_parts.habitat import discover, focused_examples

        rng = np.random.default_rng(42)
        images = rng.integers(0, 255, (10, 32, 40, 3), dtype=np.uint8)
        bank, labels = discover(images)
        rows, sub, weights, sizes = focused_examples(images)
        np.testing.assert_array_equal(np.bincount(labels.ravel()), sizes)
        np.testing.assert_array_equal(labels == weights.argmax(), sub)
        self.assertEqual(rows.shape, bank.shape)


class TrimTests(unittest.TestCase):
    def test_isolated_color(self):
        from normal_parts.habitat import trim_options

        im = np.full((60, 60, 3), 120, "B")
        mask = np.zeros(im.shape[:2], bool)
        mask[10:50, 10:50] = True
        im[12:22, 12:22] = [80, 70, 200]
        im[24:27, 24:27] = [100, 100, 100]
        best, ok = trim_options(im, mask)
        self.assertTrue(ok)
        self.assertEqual(best.sum(), 100)
        im[10:40, 10:40] = [80, 70, 200]
        self.assertFalse(trim_options(im, mask)[1])
        self.assertFalse(trim_options(im, np.ones_like(mask))[1])

    def test_trim_requires_identical_prior_and_subset(self):
        from normal_parts.habitat_trim import replay

        base = {"a": {"x": [10, 0, 0]}}
        rows = {"a": {"x": [10, 5, 8]}}
        data = {"a": {"x": [[10, 5, 8], [10, 4, 4], True]}}
        self.assertEqual(replay(base, rows, data)["a"]["x"], [10, 4, 4])
        with self.assertRaises(ValueError):
            replay(base, rows, {})
        data["a"]["x"][1] = [10, 6, 6]
        with self.assertRaises(ValueError):
            replay(base, rows, data)
