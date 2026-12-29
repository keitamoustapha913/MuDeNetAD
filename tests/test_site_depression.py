import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_depression as d


class DepressionTests(unittest.TestCase):
    def test_artificial_mark_is_local_and_repeatable(self):
        image = np.full((96, 96, 3), 110, "B")
        first, mask = d.depression(image, np.random.default_rng(42))
        second, other = d.depression(image, np.random.default_rng(42))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(mask, other)
        self.assertTrue(np.any(first[mask > 0] != 110))
        self.assertTrue(np.all(first[:5] == 110))
        self.assertTrue(np.all(image == 110))

    def test_calibration_separates_view_and_healthy_peak_checks(self):
        train = np.array([[2, 1, 1], [-1, 1, 2], [-2, 1, 3], [-1, 1, 4], [-1, 1, 5]])
        query = np.array([[5, 1, 1], [4, 1, 5]])
        np.testing.assert_allclose(
            d.adjusted(train, query, np.array([4, 5])), [[4, 3], [4, 4]]
        )

    def test_outline_keeps_peak_component_in_its_own_frame(self):
        scores = np.full((2, 48, 48), -10, "f")
        scores[1, 10:15, 10:15] = 2
        scores[1, 31:39, 31:39] = 1
        frames = np.array(
            [[[0.75, 0, 0], [0, 0.75, 0]], [[0.75, 0, 9], [0, 0.75, 4]]], "f"
        )
        mask = d.outline(scores, (1, 12, 12), frames, (64, 64))
        self.assertEqual(mask.sum(), 25)
        self.assertTrue(mask[16, 21])
        self.assertFalse(mask[39, 44])
        self.assertEqual(frames[1, 0, 0], 0.75)

    def test_bad_frame_in_one_sample_does_not_hide_another(self):
        images = np.full((2, 128, 128, 3), 100, "B")
        frames = np.array([[[[1.5, 0, 0], [0, 1.5, 0]]]] * 2, "f")
        frames[0] = np.nan
        bank = d.views(images, frames)
        self.assertTrue(np.all(bank[0] == 0))
        self.assertTrue(np.all(bank[1] == 100))
        low = np.full((1, 1, 48, 48), -2, "f")
        high = np.full((2, 1, 48, 48), -2, "f")
        high[:, :, 20:26, 20:26] = 3
        with patch.object(d, "fields", side_effect=[low, low, low, high, high]):
            result = d.propose(None, [bank[1:], bank[1:], bank], frames, (128, 128))
        self.assertEqual(set(result), {1})

    def test_fragment_across_small_gap_is_joined(self):
        scores = np.full((1, 48, 48), -10, "f")
        scores[0, 10:15, 10:15] = 2
        scores[0, 20:25, 10:15] = 1
        scores[0, 30:35, 10:15] = 1
        frame = np.array([[[0.75, 0, 0], [0, 0.75, 0]]], "f")
        mask = d.outline(scores, (0, 12, 12), frame, (48, 48))
        self.assertTrue(mask[17, 12])
        self.assertTrue(mask[27, 12])
        self.assertEqual(mask.sum(), 125)
