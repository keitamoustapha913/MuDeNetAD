import unittest

import numpy as np
import torch

from absence_neighbors import NeighborReview, features, fit_neighbor, neighborhoods
from material_absence_controls import controls


class NeighborTests(unittest.TestCase):
    def test_padding_and_center(self):
        region = np.ones((3, 3), bool)
        values = np.arange(1, 10, dtype="f")[None]
        observed = neighborhoods(values, region)
        np.testing.assert_array_equal(observed[0, 4], values[0])
        np.testing.assert_array_equal(observed[0, 0], [0, 0, 0, 0, 0, 1, 2, 4, 5])

    def test_same_histogram_different_connectivity(self):
        field = np.zeros((2, 12, 12), "f")
        field[0, 4:7, 4:7] = 1
        field[1, ::4, ::4] = 1
        region = np.ones((12, 12), bool)
        scores = features(field[:, region], region)
        self.assertEqual(scores[0, 0], 1)
        self.assertEqual(scores[1, 0], 0)

    def test_features_rotate(self):
        rng = np.random.default_rng(42)
        image = rng.random((8, 13), dtype="f")
        region = image > 0.3
        original = features(image[region][None], region)
        for turn in (1, 2, 3):
            mask = np.rot90(region, turn)
            current = features(np.rot90(image, turn)[mask][None], mask)
            torch.testing.assert_close(current, original)

    def test_fit_and_controls(self):
        train = np.zeros((18, 64, 96, 3), np.uint8)
        train[:, 10:52, 22:72, 0] = 200
        state = torch.get_rng_state()
        model = NeighborReview.fit(train, train[:8], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(model.parts), 1)
        for rows in (False, True):
            decisions = controls(model, train[:8], rows=rows)[0]["alarms"]
            self.assertEqual(decisions["0"], 8)
            self.assertEqual(decisions["1"], 0)

    def test_score_ignores_outside_and_is_repeatable(self):
        fields = np.random.default_rng(2).random((20, 10, 12), dtype="f")
        mask = np.zeros((10, 12), bool)
        mask[:5] = True
        outside = fields.copy()
        outside[:, ~mask] = 1
        for local in (True, False):
            first = fit_neighbor(fields, mask, ~mask, 7, local=local)
            second = fit_neighbor(fields, mask, ~mask, 7, local=local)
            np.testing.assert_array_equal(first(fields), second(outside))
