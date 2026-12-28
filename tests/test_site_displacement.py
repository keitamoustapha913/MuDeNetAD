import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_displacement import Displacement, predictors


class DisplacementTest(unittest.TestCase):
    def setUp(self):
        self.model = Displacement()
        self.prior = np.ones((16, 20), bool)
        self.model.blend = SimpleNamespace(material=self.prior.copy())
        self.model.envelope = np.zeros_like(self.prior)
        self.model.mask = np.ones((3, 4), bool)
        self.model.pad = 1
        self.model.low, self.model.high = np.array([3, 3]), np.array([4, 4])
        self.model.floor = 0.6
        self.model.envelope |= self.model.footprint([3, 3])
        self.model.identities = lambda color: [0, 1]

    def options(self, point, score=1):
        row = (None, 1, point, score, (1, -1))
        with patch("normal_parts.site_displacement.observe", return_value=row):
            return self.model.options(None, self.prior)

    def test_move_and_identity(self):
        position, linear, neural = self.options([10, 9])
        self.assertIs(linear, self.prior)
        expected = np.zeros_like(self.prior)
        expected[3:6, 1:5] = True
        expected[9:12, 8:12] = True
        np.testing.assert_array_equal(neural, expected)
        np.testing.assert_array_equal(position, expected)

    def test_ordinary_or_uncertain(self):
        for result in (self.options([4, 4]), self.options([10, 9], 0.5)):
            self.assertTrue(all(x is self.prior for x in result))

    def test_small_warning_is_preserved(self):
        self.prior[0] = False
        self.assertTrue(
            all(x is self.prior for x in self.model.options(None, self.prior))
        )

    def test_predict_identity_from_context(self):
        colors = [[0, 1, 0], [1, 0, 0], [100, 99, 0], [99, 100, 0]]
        state = torch.get_rng_state()
        model = Displacement()
        model.mean, model.scale, model.nets = predictors(colors, [1, 1, 0, 0], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for ids in model.identities([[98, 102, 0], [1, 1, 0]]):
            np.testing.assert_array_equal(ids, [0, 1])
