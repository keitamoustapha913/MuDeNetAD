import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_placements import Placements, locate, train


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((80, 64, 3), "f")
        self.boxes = np.array([[24, 14, 16, 12], [24, 54, 16, 12]])
        self.x[14:26, 24:40, 2] = 255
        self.x[54:66, 24:40, 1] = 255
        self.image = self.x.astype("B").repeat(4, 0).repeat(4, 1)
        self.centers = np.array([[32, 20], [32, 60]])
        self.prior = np.zeros(self.image.shape[:2], bool)
        mask = np.ones(self.x.shape[:2], bool)
        self.model = Placements(
            None,
            self.boxes,
            mask,
            self.centers - 4,
            self.centers + 4,
            self.centers,
            [self.x[b : b + h, a : a + w] for a, b, w, h in self.boxes],
            np.ones(2),
            np.ones(2),
            mask.astype("B"),
            SimpleNamespace(region=mask),
        )

    def test_learn_local_signals(self):
        rng = torch.get_rng_state()
        net = train([self.x] * 8, self.boxes, 42)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        xy, scores = locate(net, self.x)
        self.assertTrue((scores > 0).all())
        self.assertTrue((abs(xy - self.centers) <= 8).all())
        _, blank = locate(net, np.zeros_like(self.x))
        self.assertTrue((blank < 0).all())

    @patch("normal_parts.shared_placements.locate")
    def test_exchanged(self, loc):
        loc.return_value = (self.centers[::-1], np.ones(2))
        pred = self.model.options(self.image, self.prior)["complete"]
        self.assertTrue(pred[80, 128] and pred[240, 128])
        self.assertFalse(pred[160, 128])
        self.assertFalse(self.prior.any())

    @patch("normal_parts.shared_placements.locate")
    def test_missing(self, loc):
        loc.return_value = (self.centers, np.array([-1.0, 1.0]))
        image = self.image.copy()
        image[:120] = 0
        with patch(
            "normal_parts.shared_placements.variants.register",
            return_value=(image[::4, ::4].astype("f"), (0, 0)),
        ):
            pred = self.model.options(image, self.prior)["complete"]
        self.assertTrue(pred[80, 128])
        self.assertFalse(pred[240, 128])

    def test_surrounding_preserves_intact_parts(self):
        body = self.model.surrounding(self.x)
        self.assertFalse(body[20, 32] or body[60, 32])
        self.assertTrue(body[40, 32])
        self.assertTrue(self.model.body.all())
        self.assertIsNone(Placements.learn(None, [], [], 42))
