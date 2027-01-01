import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_headless as ends


class EndTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((120, 200, 3), "B")
        self.depth = np.full((120, 200), 45.0)
        self.row = (70, 20, np.array([50.0, 60.0]), np.array([1.0, 0.0]))
        self.model = SimpleNamespace(width=30, lengths=[100, 140], sizes=[100, 140])

    def test_requires_short_narrow_interior(self):
        rows = [
            self.row,
            (100, *self.row[1:]),
            (70, 30, *self.row[2:]),
            (70, 20, np.array([-90, 40]), self.row[3]),
        ]
        self.assertEqual(ends.candidates(rows, self.model, self.depth), [self.row])
        self.depth[60, 85] = 0
        self.assertEqual(ends.candidates(rows, self.model, self.depth), [])

    def test_project_either_end(self):
        a, b = [
            ends.project(self.row, self.depth.shape, 30, reverse)
            for reverse in [False, True]
        ]
        self.assertTrue(a[60, 30] and b[60, 130])
        self.assertFalse((a & b).any())
        self.assertFalse((a | b)[60, 80])

    def test_feature_reversal(self):
        self.image[:] = np.arange(200)[None, :, None]
        g = ends.strip(self.image, self.row)
        a, b = [ends.features(x).reshape(3, 4) for x in [g, g[::-1, ::-1]]]
        np.testing.assert_allclose(a, b[:, ::-1], atol=1e-5)
        self.assertGreater(a[0, -1], a[0, 0])

    def test_only_one_direction_of_cut_is_positive(self):
        self.model.matches = lambda gray, parts: (None, [(0.9, 0, 0), (0.1, 0, 0)])
        bank = [[(length, 30, *self.row[2:]) for length in (100, 140)]]
        x, y = ends.training_pairs(bank, [self.image], self.model, self.depth)
        self.assertEqual(x.shape, (36, 12))
        self.assertEqual(y.tolist(), [1, 0, 0, 0] * 9)
        self.assertIsNone(
            ends.training_pairs([[]], [self.image], self.model, self.depth)
        )

    def test_determinism(self):
        data = torch.eye(12), torch.arange(12).float() % 2
        state = torch.get_rng_state()
        a, b = [ends.train(data, 7) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(data[0]), b(data[0])))

    def test_requires_positive_and_directional_preference(self):
        model = ends.Headless(self.model, self.depth, None, 0, np.log(4))
        prior = np.zeros(self.depth.shape, bool)
        with (
            patch.object(ends, "proposals", return_value=[self.row]),
            patch.object(ends, "logits") as score,
        ):
            for pair in [[-4, -1], [1, 0.5], [1, 1]]:
                score.return_value = np.array(pair)
                choices = model.options(self.image, prior)
                self.assertTrue(choices["shape"].any())
                self.assertFalse(choices["complete"].any())
            score.return_value = np.array([-2, 1])
            self.assertTrue(model.options(self.image, prior)["complete"][60, 130])
            self.assertFalse(prior.any())
            prior[0, 0] = True
            self.assertIs(model.options(self.image, prior)["complete"], prior)

    def test_no_model_without_support(self):
        self.assertIsNone(ends.Headless.learn(None, None, [], [], 42))
