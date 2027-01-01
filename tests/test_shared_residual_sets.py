import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_residual_sets import (
    Residual,
    dominance,
    features,
    limits,
    train,
)


class ResidualTests(unittest.TestCase):
    def test_components(self):
        z = np.zeros((10, 10))
        self.assertEqual(dominance(z), 0)
        z[:2, :2] = 1
        self.assertEqual(dominance(z), 1)
        z[-2:, -2:] = 1
        self.assertEqual(dominance(z), 0.5)

    def test_validation_can_lower_minimum_but_does_not_set_margin(self):
        self.assertEqual(limits(np.array([4.0, 6.0, 1.0]), 2), (1.0, 0.0))

    def test_repeatable_without_advancing_rng(self):
        x = torch.rand(3, 10, 10, 4)
        state = torch.get_rng_state()
        a, t = train(x, 42, steps=3)
        b, u = train(x, 42, steps=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(x), b(x)))
        self.assertEqual(t, u)

    def test_exclude_discovered_part(self):
        im = np.zeros((192, 256, 3), np.uint8)
        im[65, 129] = 255
        area = np.ones((96, 128), np.uint8)
        self.assertGreater(features(im, [], area, 11).sum(), 0)
        self.assertEqual(features(im, np.array([[32, 64]]), area, 11).sum(), 0)

    def test_prior_margin_and_concentration(self):
        area = np.ones((96, 128), np.uint8)
        model = Residual(
            torch.nn.Identity(),
            0,
            dict.fromkeys(("neural", "direct"), (0.15, 0.10)),
            area,
            11,
        )
        im = np.zeros((96, 128, 3), np.uint8)
        prior = np.zeros_like(area, bool)
        z = np.zeros((10, 10))
        with patch.object(
            model, "fields", return_value={"neural": z, "direct": z}
        ) as fields:
            prior[0, 0] = True
            self.assertTrue(
                all(v is prior for v in model.options(im, [], prior).values())
            )
            fields.assert_not_called()
            prior.fill(False)
            z[:2, :2] = 1
            r = model.options(im, [], prior)
            self.assertTrue(r["complete"].all() and r["direct"].all())
            z[-2:, -2:] = 1
            r = model.options(im, [], prior)
            self.assertFalse(r["complete"].any() or r["direct"].any())
            self.assertTrue(r["buffered"].all())
            z[:2, 2:4] = 1
            r = model.options(im, [], prior)
            self.assertTrue(r["minimum"].all())
            self.assertFalse(r["buffered"].any())
