import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_tip_window as tip


class TipTests(unittest.TestCase):
    def part(self, y=25):
        pixels = np.zeros((31, 184), "B")
        pixels[:, :116] = 150
        r = tip.strip.Strip(np.array([10, y]), np.array([1.0, 0.0]), 0.8, pixels)
        return tip.strip.Part(r, 65, 90)

    def test_texture_control(self):
        r = self.part().strip
        r.pixels[:] = np.tile(np.arange(4) * 50, 46)
        a = tip.vector(r).reshape(95, 7, 12)
        plain = tip.vector(r, True).reshape(95, 7, 12)
        np.testing.assert_array_equal(a[:, :5], plain[:, :5])
        self.assertFalse(plain[:, 5:].any())
        self.assertGreater(a[:, 6].mean(), 0.5)

    def test_healthy_training(self):
        row = self.part().strip
        self.assertIsNone(tip.train([[row]], 100, 42))
        state = torch.get_rng_state()
        net = tip.train([[row]] * 8, 100, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        scores = net(torch.tensor(tip.vector(row))).detach().numpy()
        self.assertGreater(scores[80, 0], scores[40, 0])

    def test_spans_and_strict_threshold(self):
        found = [(5, self.part()), (4, self.part(65))]
        single = tip.outline(found, 4, (100, 151), (90, 175))
        self.assertTrue(single[25, 90])
        self.assertFalse(single[25, 130])
        self.assertFalse(single[65].any())
        double = tip.outline(found, 3, (100, 151), (90, 175))
        self.assertTrue(double[[25, 65], 130].all())

    def test_existing_long_companion_selects_short_end(self):
        first = self.part()
        companion = self.part(65)
        companion.strip.pixels[:] = np.tile(np.arange(4) * 50, 46)
        only = tip.outline([(5, first)], 4, (100, 151), (90, 175), adjust=True)
        both = tip.outline(
            [(5, first), (0, companion)], 4, (100, 151), (90, 175), adjust=True
        )
        self.assertTrue(only[25, 130])
        self.assertFalse(both[25, 130])
        self.assertTrue(both[25, 90])

    @patch.object(tip, "score")
    def test_conservative_decision(self, score):
        checks = tip.Tips(
            SimpleNamespace(ends=(100, 151)),
            {False: None, True: None},
            {False: 0, True: 0},
        )
        prior = np.ones((90, 175), bool)
        self.assertIs(checks.options(None, prior)["joint"], prior)
        score.assert_not_called()
        score.return_value = [(1, self.part())]
        out = checks.decide([], ~prior)
        self.assertTrue(out["calibrated"].any())
        self.assertFalse(out["joint"].any())

    def test_no_source(self):
        self.assertIsNone(tip.Tips.learn(None, [], [], 42))
        self.assertIsNone(tip.Tips.learn(SimpleNamespace(ends=(88, 140)), [1], [1], 42))
