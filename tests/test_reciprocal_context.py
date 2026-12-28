import unittest

import numpy as np
import torch

from normal_parts import reciprocal_context as rc
from normal_parts.reciprocal_context_check import localization, regions


class ContextTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((8, 24))
        self.parts = [(abs(y - 4) < 2) & (abs(x - i) < 2) for i in (4, 19)]
        self.grid = np.random.default_rng(42).integers(
            0, 255, (24, 8, 24, 3), dtype=np.uint8
        )

    def test_masked_region_cannot_see_its_own_target(self):
        net = rc.network(3)
        x = torch.randn(8, 3, 3)
        old = rc.predict(net, x)
        x[:, 1] += 50
        torch.testing.assert_close(rc.predict(net, x)[:, 1], old[:, 1])

    def test_partition_rotation_and_mass(self):
        dist, limit = rc.distances(self.parts)
        weights = rc.partition(dist, limit)
        self.assertTrue((weights >= 0).all())
        torch.testing.assert_close(weights.sum(1), torch.ones(len(weights)))
        rotated, _ = rc.distances([np.rot90(p) for p in self.parts])
        torch.testing.assert_close(
            rotated.reshape(24, 8, 2), torch.rot90(dist.reshape(8, 24, 2))
        )

    def test_training_is_repeatable_and_scoring_is_per_image(self):
        data = rc.pixels(self.grid)
        state = torch.get_rng_state()
        radius, w = rc.extent(data, self.parts, 42, steps=10)
        self.assertEqual(radius, rc.extent(data, self.parts, 42, steps=10)[0])
        model = rc.fit(data, w, 42, steps=10)
        np.testing.assert_allclose(
            model.errors(self.grid[:1]), model.errors(self.grid)[:1], rtol=1e-4
        )
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_logical_overlap_counts_good_false_positives(self):
        model = rc.Context(torch.eye(3), None, None, None)
        photos = np.zeros((3, 1, 3, 3))
        truth = np.array([[[1, 0, 0]], [[0, 0, 0]], [[1, 0, 0]]], bool)
        errors = np.array([[4, 0, 0]] * 3)
        groups = ["logical_anomalies", "good", "structural_anomalies"]
        self.assertEqual(
            localization(
                regions(model, errors, np.ones((1, 3)), photos), groups, truth
            ),
            (1, 0.66667, 1.0),
        )
