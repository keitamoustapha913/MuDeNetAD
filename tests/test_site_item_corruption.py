import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_item_corruption as review


class CorruptionTests(unittest.TestCase):
    def test_seeded_fit_leaves_generator_and_input_unchanged(self):
        x = torch.randn(4, 3, 80, 80)
        before = x.clone()
        state = torch.get_rng_state()
        a = review.fit(x, 3, steps=1)
        b = review.fit(x, 3, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(x, before))
        torch.testing.assert_close(a(x), b(x))

    def test_view_inversion_preserves_item_and_location(self):
        x = torch.zeros(6, 3, 80, 80)
        x[4, :, 4:8, 12:16] = 1
        scores = review.score(
            lambda a: torch.nn.functional.avg_pool2d(a[:, :1], 4), x, 3
        )
        self.assertEqual(scores[1, 1, 1, 3], 1)
        self.assertEqual(scores.sum(), 1)

    def test_outline_keeps_peak_component_on_selected_item(self):
        field = np.zeros((2, 20, 20), "f")
        self.assertIsNone(review.outline(field, None, 10, (100, 100)))
        field[1, 9:11, 9:11] = 3
        field[1, 2:4, 2:4] = 1
        mask = review.outline(field, np.array([[10, 10], [70, 70]]), 20, (100, 100))
        self.assertTrue(mask[70, 70])
        self.assertFalse(mask[10, 10])
        self.assertFalse(mask[56, 56])

    def test_calibration_excludes_test_images(self):
        bank = np.zeros((1, 1, 80, 80, 3), "B")
        selected = {
            1: (np.array([[20, 20]]), bank[0]),
            2: (np.array([[20, 20]]), bank[0]),
        }
        data = (bank, [bank[0]], selected, 10, (40, 40))
        field = np.zeros((3, 1, 20, 20), "f")
        field[:, 0, 10, 10] = [1, 2, 4]
        with (
            patch.object(review.items, "samples", return_value=[data]),
            patch.object(review, "fit"),
            patch.object(review, "score", side_effect=[np.array([3]), field]),
        ):
            a, b, c = list(review.inspect(None, range(3), [1, 0, 0], 42))
        self.assertEqual(a, (None, None))
        self.assertTrue(b[0].any())
        self.assertIsNone(b[1])
        self.assertTrue(c[1].any())
