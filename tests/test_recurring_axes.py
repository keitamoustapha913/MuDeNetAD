import unittest

import numpy as np
import torch

from recurring_axes import discover, periodic_peaks, refine


def panels(x, y, seed):
    rng = np.random.default_rng(seed)
    images = rng.integers(10, 30, (8, 80, 120, 3), dtype=np.uint8)
    images[:, :, x] = 90
    images[:, y] = 90
    return images


class RecurringAxesTest(unittest.TestCase):
    def test_selects_periodic_subset_without_absolute_contrast(self):
        profile = np.zeros(136)
        profile[[6, 36, 66, 96, 126]] = 0.003
        profile[[10, 14, 15, 104]] = 0.0004
        np.testing.assert_array_equal(periodic_peaks(profile), [6, 36, 66, 96, 126])
        self.assertIsNone(periodic_peaks(np.zeros(140)))
        self.assertIsNone(periodic_peaks(profile[:65]))

    def test_refine_corrects_small_shifts(self):
        profile = np.zeros(45)
        profile[[5, 16, 27, 38]] = 1
        np.testing.assert_array_equal(
            refine(profile, np.array([6, 15, 27, 37])), [5, 16, 27, 38]
        )

    def test_healthy_splits_must_agree(self):
        x = [5, 27, 49, 71, 93, 115]
        y = [7, 29, 51, 73]
        a = panels(x, y, 0)
        b = panels(x, y, 1)
        state = torch.get_rng_state()
        axes = discover(a, b, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNotNone(axes)
        for actual, expected in zip(axes, [x, y], strict=True):
            np.testing.assert_array_equal(actual, expected)
        self.assertIsNone(discover(a, panels(x[1:], y, 1), 42))
        self.assertIsNone(discover(a, np.zeros_like(b), 42))
        with self.assertRaises(ValueError):
            discover(a, b[:, :-1], 42)

    def test_partial_highlight_is_not_a_divider(self):
        x = [5, 27, 49, 71, 93, 115]
        y = [7, 29, 51, 73]
        a = panels(x, y, 0)
        b = panels(x, y, 1)
        b[:, 18, 30:90] = 255
        axes = discover(a, b, 42, robust=True)
        self.assertIsNotNone(axes)
        for actual, expected in zip(axes, [x, y], strict=True):
            np.testing.assert_array_equal(actual, expected)
