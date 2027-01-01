import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_strands import Strands, examples, traits


class StrandsTest(unittest.TestCase):
    def test_reflection_and_permutation(self):
        parts = [(0.09, 0.85), (0.3, 0.55)]
        mirrored = [(1 - b, 1 - a) for a, b in reversed(parts)]
        torch.testing.assert_close(traits(parts), traits(mirrored).flip(0))
        self.assertEqual(traits(parts)[1, 2], 1)
        self.assertEqual(traits([]).shape, (0, 4))

    def test_only_crops_are_labeled(self):
        samples = list(examples([[], [(0.1, 0.9)]], 42))
        self.assertGreater(len(samples), 2)
        self.assertEqual(samples[0][1], [0])
        self.assertEqual(samples[-1][1], [0, 0])
        for x, y in samples[1:-1]:
            self.assertEqual(y, [0, 1])
            self.assertLess(x[1, 1], x[0, 1])

    def test_missing_support(self):
        self.assertIsNone(Strands.learn(None, [], [], 42))
        self.assertIsNone(Strands.learn(object(), [], [None], 42))

    @patch("normal_parts.shared_strands.segments")
    def test_calibration_and_outline(self, segments):
        prior = np.zeros((20, 40), bool)
        prior[3:6, 2:37] = True
        fragment = np.zeros_like(prior)
        fragment[10:13, 12:20] = True
        segments.return_value = [((0.05, 0.95), prior), ((0.3, 0.5), fragment)]
        net = torch.nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            net.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
        model = Strands(None, net, 1.0)
        self.assertIs(model.options(None, prior)["complete"], prior)
        model.limit = 0.0
        opts = model.options(None, prior)
        np.testing.assert_array_equal(opts["raw"], fragment)
        self.assertEqual(opts["complete"].sum(), 50)
        self.assertFalse((prior & opts["complete"]).any())
        self.assertEqual(prior.sum(), 105)
        segments.return_value = segments.return_value[:1]
        self.assertIs(model.options(None, prior)["complete"], prior)

    @patch("normal_parts.shared_strands.segments")
    def test_fit_handles_duplicate_complete_links(self, segments):
        segments.return_value = [((0.1, 0.9), None)]
        model = Strands.learn(object(), [None] * 12, [None], 42)
        complete = [(0.1, 0.9), (0.1, 0.9)]
        short = [(0.1, 0.9), (0.3, 0.6)]
        self.assertLessEqual(model.net(traits(complete)).max().item(), model.limit)
        self.assertGreater(model.net(traits(short))[1].item(), model.limit)
