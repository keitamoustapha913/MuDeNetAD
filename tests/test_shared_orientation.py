import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from normal_parts.shared_orientation import Orientation, match, rotate


class Fixed(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.index = index

    def forward(self, x):
        return torch.eye(8)[self.index : self.index + 1]


class OrientationTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((80, 80, 3), "f")
        t = np.random.default_rng(42).uniform(10, 250, (24, 24, 3)).astype("f")
        self.x[28:52, 28:52] = np.rot90(t, -1)
        self.model = Orientation(
            np.array([28, 28, 24, 24]), [t], Fixed(2), 5, 0, (10, 10)
        )
        self.prior = np.zeros((320, 320), bool)

    def options(self):
        with patch(
            "normal_parts.shared_orientation.register", return_value=(self.x, (0, 0))
        ):
            return self.model.options(None, self.prior)

    def test_find_center_after_quarter_turn(self):
        cost, _, center = match(self.x, self.model.box, self.model.templates[0], 2)
        self.assertLess(cost, 1)
        np.testing.assert_allclose(center, [39.5, 39.5])
        self.assertTrue(self.options()["complete"][160, 160])
        self.assertFalse(self.prior.any())

    def test_disagreement_preserves_prior(self):
        self.model.net = Fixed(0)
        out = self.options()
        self.assertTrue(out["template"].any())
        self.assertFalse(out["complete"].any())

    def test_quiet_margin_restricts_mask(self):
        self.model.boundary = 1000
        out = self.options()
        self.assertLess(out["complete"].sum(), out["whole"].sum())
        self.assertTrue(out["complete"][160, 160])

    def test_upright_and_ineligible(self):
        self.x[28:52, 28:52] = self.model.templates[0]
        self.assertFalse(self.options()["complete"].any())
        self.assertIsNone(Orientation.learn(None, [], [], 42))
        for k in range(8):
            self.assertFalse(rotate(self.x, k)[0, 0].any())
