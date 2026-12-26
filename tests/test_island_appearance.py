import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.island_appearance import (
    IslandAppearance,
    IslandInspector,
    discover,
    fit_network,
)
from normal_parts.island_appearance_results import replay


class TestIslands(unittest.TestCase):
    def test_learn_from_separated_regions(self):
        images = np.zeros((10, 96, 180, 3), np.uint8)
        images[:, 20:65, 10:65] = 180
        images[:, 25:70, 110:162] = 200
        self.assertEqual(discover(images)[-1], 2)
        self.assertEqual(discover(images.transpose(0, 2, 1, 3))[-1], 2)
        images[0, :, 110:] = 0
        self.assertIsNone(discover(images))

    def test_distance_and_random_state(self):
        x = torch.eye(4)
        state = torch.get_rng_state()
        net = fit_network(x, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        model = IslandAppearance((), net, x, {})
        np.testing.assert_allclose(model.errors(x)[:, 1], 0)
        self.assertAlmostEqual(model.errors(torch.zeros(1, 4))[0, 1], 0.25)

    def test_replace_only_when_supported(self):
        prior = Mock()
        mask = np.eye(2, dtype=bool)
        prior.predict.return_value = mask
        inspector = IslandInspector(prior, None)
        self.assertIs(inspector.predict(None), mask)
        inspector.appearance = Mock()
        inspector.appearance.masks.return_value = {"network_1": ~mask}
        self.assertIs(inspector.predict(None), mask)
        inspector.appearance.masks.return_value = {"nearest_1": ~mask}
        np.testing.assert_array_equal(inspector.predict(None), ~mask)

    def test_counts(self):
        prior = {"x": [5, 2, 4]}
        self.assertEqual(replay(prior, {"layout": None})["nearest_1"], prior)
        data = {
            "layout": [16, 20, 2],
            "limits": {"network": 1, "nearest": 1},
            "images": {"x": [5, {"nearest_1": [3, 4]}]},
        }
        self.assertEqual(replay(prior, data)["nearest_1"]["x"], [5, 3, 4])
        data["images"]["x"][1]["both_1"] = [1, 1]
        with self.assertRaises(ValueError):
            replay(prior, data)
