import unittest

import numpy as np
from torch import nn

from normal_parts.shared_casing import Casing


class Pair:
    level = 90
    center = np.array([80, 40])
    scale = 100

    def points(self, image):
        return np.array([[30.0, 40.0]])


class Bright(nn.Module):
    def forward(self, x):
        return x[:, :, :1] - 0.2


class TestCasing(unittest.TestCase):
    def setUp(self):
        self.model = Casing(Bright(), np.array([1.0, 0.0]), 400, 20, 0.5)
        self.image = np.zeros((80, 160, 3), np.uint8)
        self.image[30:51, 20:41, 2] = 255
        self.image[39:42, 41:131, 2] = 255
        self.prior = np.zeros((80, 160), bool)
        self.prior[5, 5] = True

    def test_loose_tip(self):
        result = self.model.options(Pair(), self.image, self.prior)
        self.assertTrue(result["missing"][40, 130])
        self.assertFalse(result["complete"][40, 30])
        self.assertFalse(result["complete"][5, 5])
        self.assertTrue(self.prior[5, 5])

    def test_gray_partner_triggers_only_appearance(self):
        self.image[30:51, 120:141] = 160
        result = self.model.options(Pair(), self.image, self.prior)
        np.testing.assert_array_equal(result["missing"], self.prior)
        self.assertTrue(result["complete"][40, 139])
        self.assertFalse(result["complete"][40, 30])

    def test_ordinary_partner_keeps_prior(self):
        self.image[30:51, 120:141, 2] = 255
        result = self.model.options(Pair(), self.image, self.prior)
        np.testing.assert_array_equal(result["complete"], self.prior)

    def test_preserve_absence_and_decline_unpaired_training(self):
        self.assertIsNone(Casing.learn(None, [], 42))
        self.prior[:] = True
        self.assertTrue(
            self.model.options(Pair(), self.image, self.prior)["complete"].all()
        )
