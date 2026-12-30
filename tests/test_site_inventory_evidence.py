import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_inventory_evidence as review


class EvidenceTests(unittest.TestCase):
    def test_require_support_for_each_size(self):
        expected = np.array([50, 80])
        rows = np.array([[50]] * 3 + [[80]] * 3)
        self.assertFalse(review.incomplete(rows, expected))
        self.assertTrue(review.incomplete(rows[:-1], expected))
        self.assertFalse(review.incomplete(rows * 2, expected * 2))

    def test_edge_requires_positive_scores_across_levels(self):
        rows = np.zeros((6, 6))
        rows[:, 5] = [10, 10, 20, 20, 30, 30]
        fields = np.zeros((6, 19, 16), "f")
        fields[1::2, :, 3] = -0.5
        v = rows, None, None, fields
        with patch.object(
            review.short, "support", return_value=(8, np.array([0, 2, 4]))
        ):
            self.assertEqual(review.contrast(v, np.ones(6), 23), 4)
            self.assertEqual(review.contrast(v, np.array([1, 1, 1, 1, -1, 1]), 23), 0)
            fields.fill(0)
            self.assertEqual(review.contrast(v, np.ones(6), 23), 0)

    def test_mass_is_sum_of_foreground_probabilities_inside_region(self):
        roi = np.zeros((8, 8), bool)
        roi[:2] = True
        net = torch.nn.Linear(9, 1)
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.zeros_(net.bias)
        model = SimpleNamespace(roi=roi, net=(net, torch.zeros(9), torch.ones(9)))
        self.assertEqual(review.mass(np.zeros((16, 16, 3), "B"), model), 8)

    def test_alignment_follows_an_oblique_bright_strip(self):
        image = np.zeros((100, 130, 3), "B")
        y, x = np.indices(image.shape[:2])
        image[abs(y - 30 - 0.2 * (x - 10)) < 6] = 200
        axis = np.array([1.0, 0.0])
        start = np.array([10.0, 30.0])
        direction = review.align(image)(start, axis, 90)
        self.assertAlmostEqual(direction[1] / direction[0], 0.2, delta=0.03)
        np.testing.assert_array_equal(review.align(image * 0)(start, axis, 90), axis)
