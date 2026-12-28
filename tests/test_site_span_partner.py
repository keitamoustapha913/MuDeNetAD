import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_span_partner import Span, fit_partner, predict, repair


class PartnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = torch.get_rng_state()
        cls.model = fit_partner([[10, 30], [30, 10]] * 5, 42)
        cls.after = torch.get_rng_state()
        cls.limits = np.array([10, 30]), 3.0, 1.0
        cls.patterns = np.ones((2, 5, 50), np.uint8)
        y, x = np.indices((5, 50))
        cls.grid = np.stack([np.stack([x, y + k], -1) for k in (0, 10, 20)])

    def test_learns_both_orders_without_changing_random_state(self):
        self.assertTrue(torch.equal(self.before, self.after))
        inp = np.array([[10, 30], [30, 10], [10, 10], [30, 30]])
        np.testing.assert_allclose(
            predict(self.model, inp), 40 - inp[:, ::-1], atol=0.5
        )

    def mask(self, a, b, partner=True):
        return repair(
            (np.array([3, 2, 0]), np.array([a, b, 0]), self.grid),
            self.limits,
            self.patterns,
            self.model if partner else None,
            (25, 50),
        )

    def test_healthy_pair_in_either_order(self):
        for a, b in [(10, 30), (30, 10)]:
            self.assertFalse(self.mask(a, b).any())

    def test_duplicate_lengths_mark_both_possible_repairs(self):
        for neural in (False, True):
            m = self.mask(10, 10, neural)
            self.assertTrue(m[2, 20] and m[12, 20])
            self.assertFalse(m[2, 4] or m[2, 35])

    def test_unknown_length_does_not_accuse_healthy_partner(self):
        m = self.mask(10, 20)
        self.assertFalse(m[:5].any())
        self.assertTrue(m[12, 25])
        self.assertFalse(self.mask(18, 19).any())

    @patch("normal_parts.site_span_partner.modes", return_value=[12])
    def test_single_mode_abstains(self, _):
        self.assertIsNone(Span.learn([], [], 42))

    @patch("normal_parts.site_span_partner.extent_mass.mass", return_value=0)
    @patch("normal_parts.site_span_partner.extent_dense.observe")
    def test_missing_requires_low_mass_and_weak_candidate(self, observe, mass):
        m = Span((self.patterns,), self.limits, self.model, None, 2.0, 5.0)
        prior = np.zeros((25, 50), bool)
        region = ~prior
        for strength, amount, alarm in ((1, 1, True), (2, 1, False), (1, 5, False)):
            observe.return_value = (
                np.array([3, strength, 0]),
                np.array([10, 30, 0]),
                self.grid,
            )
            mass.return_value = amount
            a, b, c, d = m.options(None, prior, region)
            self.assertFalse(a.any() or b.any())
            self.assertEqual(c.all(), alarm)
            self.assertEqual(d.all(), alarm)
