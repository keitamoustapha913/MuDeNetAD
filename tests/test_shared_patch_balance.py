import unittest

import numpy as np
import torch

from normal_parts import shared_patch_balance as balance


class BalanceTests(unittest.TestCase):
    def test_discovers_repeated_parts_and_ignores_specks(self):
        images = np.zeros((10, 16, 24), "B")
        images[:9, 2:6, 2:6] = 200
        images[:9, 7:11, 15:19] = 200
        images[:, 14, 11] = 220
        support, _, points = balance.discover(images)
        self.assertEqual(support, 9)
        self.assertEqual(points.shape, (9, 2, 2))
        self.assertIsNone(balance.discover(images[1:]))

    def test_rejects_large_and_small_blob_pair(self):
        images = np.zeros((10, 16, 24), "B")
        images[:, 2:6, 2:6] = 200
        images[:, 7:10, 15:18] = 200
        self.assertIsNone(balance.discover(images))

    def test_matching_is_independent_of_detection_order(self):
        points = np.array([[[1, 2], [9, 8]], [[7, 8], [3, 2]]])
        for seed in (42, 7):
            centers = balance.match(points, seed)
            np.testing.assert_array_equal(
                centers[centers[:, 0].argsort()], [[2, 2], [8, 8]]
            )

    def test_hidden_amount_cannot_leak_into_own_prediction(self):
        x = torch.tensor([[1.0, 2.0, 3.0]])
        features = balance.hidden(x)
        x[0, 1] = 99
        updated = balance.hidden(x)
        torch.testing.assert_close(features[:, 1], updated[:, 1])
        self.assertFalse(torch.equal(features[:, 0], updated[:, 0]))

    def test_network_fits_only_normal_prefix(self):
        values = np.linspace(0.5, 1.5, 24, dtype="f").reshape(12, 2)
        original = balance.expected(values, 10, 42)
        values[11, 0] = 500
        again = balance.expected(values, 10, 42)
        np.testing.assert_allclose(original[:11], again[:11])
        self.assertAlmostEqual(original[11, 0], again[11, 0])

    def test_calibration_excludes_test_extremes(self):
        x = np.array([[1.0, 2.0], [0.8, 2.1], [0.5, 3.0], [0, 9.0]])
        low, high = balance.warnings(x, np.ones_like(x), 2)
        self.assertFalse(low[:2].any() or high[:2].any())
        regions = np.array([[0, 0, 1, 1]])
        fg = np.array([[False, True, True, False]])
        out = balance.outline(regions, fg, low[2], high[2])
        np.testing.assert_array_equal(out, [[True, True, True, False]])

    def test_choice_uses_prediction_error_with_simple_tie_break(self):
        self.assertEqual(balance.choose({"average": 0.1, "network": 0.1}), "average")
        self.assertEqual(balance.choose({"average": 0.3, "network": 0.1}), "network")

    def test_shortage_keeps_empty_region_and_bounds_visible_part(self):
        region = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        fg = np.array([[False, False, True, False], [False, False, True, False]])
        out = balance.localize(
            region,
            fg,
            np.array([True, True]),
            np.array([False, False]),
            np.array([2, 4]),
        )
        np.testing.assert_array_equal(
            out, [[True, True, True, False], [True, True, True, False]]
        )
