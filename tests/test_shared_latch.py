import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_latch import Inspector, Latch, Patch, geometry, project, train


class LatchTest(unittest.TestCase):
    def setUp(self):
        field = np.zeros((201, 121), "f")
        field[:, 70:105] = 200
        field[::31, 70:105] = 0
        self.patch = Patch(np.array([100, 100]), np.eye(2), 160, field)

    def test_spacing_and_edge_from_repeating_material(self):
        self.assertEqual(geometry([self.patch], 100), (31, 104))
        self.patch.field[:] = 0
        self.assertIsNone(geometry([self.patch], 100))
        self.assertIsNone(geometry([], 100))

    def test_mirror_scores_above_normal_without_changing_random_state(self):
        state = torch.get_rng_state()
        net = train([self.patch], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        x = torch.tensor(self.patch.features())
        self.assertGreater(
            float(net(x.flip(1)).detach().mean()), float(net(x).detach().mean())
        )

    def test_rotated_projection(self):
        self.patch.field[86:115, 30:54] = 200
        self.patch.axes = np.array([[0, 1], [-1, 0]])
        mask = project(self.patch, 0, 31, 104, 100, (201, 201))
        y, x = np.where(mask)
        self.assertEqual((x.min(), x.max(), y.min(), y.max()), (85, 115, 70, 144))

    def test_extra_component_preserves_prior(self):
        signal = np.zeros(201)
        signal[100] = 10
        pair = SimpleNamespace(points=lambda image: np.zeros((3, 2)), level=99)
        model = Latch(pair, None, None, 31, 104, [51, 5])
        prior = np.zeros((201, 201), bool)
        with patch(
            "normal_parts.shared_latch.rank",
            return_value=[(-10, None, None), (10, self.patch, signal)],
        ):
            result = model.options(None, prior)
        self.assertIs(result["complete"], prior)
        self.assertTrue(result["unguarded"].any())

    def test_fallback(self):
        self.assertIsNone(Latch.learn(None, [], [], 42))
        model = Inspector(SimpleNamespace(predict=lambda image: image), None)
        self.assertIs(model.predict(self.patch), self.patch)
