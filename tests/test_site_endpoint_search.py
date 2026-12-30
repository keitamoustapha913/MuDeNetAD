import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_endpoint_search as search


class EndpointSearchTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((140, 180, 3), "B")
        grid = np.zeros((3, 49, 106, 2), "f")
        grid[..., 0] = np.arange(106)
        grid[..., 1] = np.arange(49)[:, None] + np.arange(3)[:, None, None] * 45
        self.record = np.ones(3), np.array([1, 58, 1]), grid
        pattern = np.zeros((49, 106), "B")
        pattern[21:28, :86] = 1
        self.detector = (None, None, None, 10, [pattern, pattern])
        self.expected = np.array([58, 86])

    def review(self):
        return search.review(
            self.image, self.record, self.detector, None, None, self.expected
        )

    def test_corrects_only_the_collapsed_axis(self):
        axes = self.record[2][:2].copy()
        axes[..., 0] += 20
        with patch.object(search, "measure", return_value=(np.array([57, 59]), axes)):
            out = self.review()
        self.assertTrue(out[24, 100] and out[69, 65])
        self.assertFalse(out[24, 65] or out[69, 100])
        np.testing.assert_array_equal(self.record[1], [1, 58, 1])
        self.assertEqual(self.record[2][0, 24, 0, 0], 0)

    def test_abstains_on_unrelated_lengths_or_duplicate_geometry(self):
        axes = self.record[2][:2].copy()
        with patch.object(search, "measure", return_value=(np.array([85, 58]), axes)):
            self.assertIsNone(self.review())
        axes[0] = axes[1]
        with patch.object(search, "measure", return_value=(np.array([58, 58]), axes)):
            self.assertIsNone(self.review())

    def test_requires_exactly_one_failed_measurement(self):
        self.record[1][:2] = 1
        self.assertIsNone(self.review())
        self.record[1][:2] = [58, 86]
        self.assertIsNone(self.review())

    def test_fit_preserves_random_state(self):
        pairs = np.array([[[[10, 20], [70, 20]], [[10, 80], [98, 80]]]], float)
        state = torch.random.get_rng_state()
        model = search.fit([self.image], pairs, 10, self.expected, 42, steps=1)
        self.assertFalse(model.training)
        torch.testing.assert_close(torch.random.get_rng_state(), state)
        self.assertIsNone(search.fit([self.image], pairs * 0, 10, self.expected, 42))
