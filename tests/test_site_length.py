import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_length import count, inspect, select


class TestLength(unittest.TestCase):
    def test_normal_pair(self):
        stats = [1, -1, 0, [12, 24], 0, 0]
        self.assertEqual(
            select(stats, 0, 4, 20, {"typical": [12, 24], "tolerance": 3}), "clear"
        )
        self.assertEqual(
            select(stats, 0, 3, 20, {"typical": [12, 24], "tolerance": 3}), "keep"
        )
        stats[1] = 1
        self.assertEqual(
            select(stats, 0, 4, 20, {"typical": [12, 24], "tolerance": 3}), "keep"
        )
        with self.assertRaises(ValueError):
            select(stats, 0, 5, 20, {"typical": [12, 24], "tolerance": 3})

    def test_projection(self):
        stats = [1, -1, 0, [12, 12], 1, 0]
        self.assertEqual(
            select(stats, 25, 0, 20, {"typical": [12, 24], "tolerance": 3}), "aligned"
        )
        self.assertEqual(
            select(stats, 0, 0, 20, {"typical": [12, 24], "tolerance": 3}), "keep"
        )
        stats[-1] = 2
        self.assertEqual(
            select(stats, 25, 2, 20, {"typical": [12, 24], "tolerance": 3}), "keep"
        )

    def test_combined_limits(self):
        evidence = {"typical": [12, 24], "tolerance": 3}
        stats = [1, -1, 0, [14, 22], 0, 0]
        self.assertEqual(select(stats, 0, 4, 20, evidence), "keep")
        stats = [1, -1, 0, [12, 12], 1, 0]
        self.assertEqual(select(stats, 41, 0, 20, evidence), "keep")

    def test_votes(self):
        model = Mock()
        model.length.model.accepts.return_value = True
        model.rotated_votes.return_value = 3
        stats = [1, -1, 0, [12, 24], 0, 0]
        self.assertEqual(count(model, None, stats, {}), 4)
        self.assertEqual(count(model, None, stats, {"aligned": True}), 1)
        model.rotated_votes.assert_called_once()

    @patch("normal_parts.site_length.extent_dense")
    def test_unrelated_equal_area(self, dense):
        mask = np.eye(2, dtype=bool)
        inventory, model = Mock(), Mock()
        inventory.limits = [None, None, 1]
        inventory.dense = [None]
        dense.observe.return_value = ([0, 0, 0],)
        dense.outline.return_value = ~mask
        self.assertIs(inspect(mask, mask, inventory, model), mask)
        model.measure.assert_not_called()
