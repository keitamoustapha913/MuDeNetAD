import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_cell_boundaries as boundaries
from normal_parts import site_divider_context as context


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.cells = np.zeros((4, 96, 120), bool)
        for i in range(4):
            y = 6 + 44 * (i // 2)
            x = 8 + 56 * (i % 2)
            self.cells[i, y : y + 40, x : x + 48] = True

    def test_adjacent_regions_ignore_diagonals_and_input_order(self):
        strips = list(boundaries.regions(self.cells, (96, 120)))
        self.assertEqual(len(strips), 4)
        self.assertEqual([axis for axis, _, _ in strips], [0, 0, 1, 1])
        self.assertEqual(strips, list(boundaries.regions(self.cells[::-1], (96, 120))))
        self.assertEqual(strips[0], (0, slice(6, 46), slice(44, 77)))
        self.assertFalse(list(boundaries.regions(self.cells[[0, 3]], (96, 120))))

    def test_hidden_profile_is_excluded_and_flat_measurement_has_zero_strength(self):
        raw = np.full((2, 2, 4, 33), 20, "f")
        raw[:, :, :, 13:19] += 80
        raw[1, 1] = 35
        normalized = context.normalize(raw)

        def model(x):
            self.assertTrue(torch.all(x[:, model.index] == 0))
            model.index += 1
            return torch.from_numpy(np.repeat(normalized[:1], 2, 0))

        model.index = 0
        scores = boundaries.strength(model, raw, normalized)
        np.testing.assert_allclose(scores, [[80, 80], [80, 0]], atol=0.001)

    def test_detect_multiple_missing_boundaries_with_healthy_training_only(self):
        strips = list(boundaries.regions(self.cells, (96, 120)))
        raw = np.full((8, 4, 4, 33), 20, "f")
        raw[:, :, :, 14:19] = 120
        test = raw[:2].copy()
        test[1, [0, 3]] = 20
        healthy = raw, context.normalize(raw)
        state = torch.random.get_rng_state()
        changes = boundaries.detect(
            healthy, healthy, (test, context.normalize(test)), strips, (96, 120), 42
        )
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(list(changes), [1])
        self.assertTrue(changes[1][20, 60])
        self.assertTrue(changes[1][48, 80])
        self.assertFalse(changes[1][70, 60])

    @patch.object(boundaries, "layout")
    def test_insufficient_context_declines(self, layout):
        images = [np.zeros((2, 96, 120, 3), "B")] * 3
        for cells in (None, self.cells[:2]):
            layout.return_value = cells
            self.assertEqual(boundaries.review(images, None), {})

    def test_partial_bridge_recovery_preserves_orientation(self):
        from normal_parts.site_cell_conservation import split_layout

        frequency = self.cells.any(0).astype("f")
        frequency[20:23, 56:64] = 0.53
        for direction in (0, 1):
            view = np.rot90(frequency, direction)
            self.assertIsNone(split_layout(view, 50, 4))
            cells = split_layout(view, 50, 4, recover=True)
            self.assertEqual(len(cells), 4)
            self.assertEqual(len(list(boundaries.regions(cells, view.shape))), 4)
            np.testing.assert_array_equal(cells.any(0), view == 1)
        frequency[20:23, 56:64] = 1
        self.assertIsNone(split_layout(frequency, 50, 4, recover=True))
