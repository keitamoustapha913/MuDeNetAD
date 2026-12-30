import unittest

import numpy as np
import torch

from normal_parts.repeated_subparts import align, infer, layout, profiles, region
from normal_parts.repeated_subparts_results import extend


class RepeatedSubparts(unittest.TestCase):
    def setUp(self):
        im = np.zeros((160, 320, 3), np.uint8)
        im[56:104, 42:79, 2] = 220
        self.view = align(im, ((52, 80), (53, 56), 0), 0)
        self.params = [16.0, 8.0, 22, 59]

    def test_alignment_and_extent(self):
        rows = profiles(self.view, self.params)
        self.assertEqual(rows.shape, (3, 37))
        full, tip = [
            region(self.view, self.params, 0, 3, narrow) for narrow in (False, True)
        ]
        self.assertTrue(np.all(tip <= full))
        self.assertLess(tip.sum(), full.sum())
        self.assertTrue(full[128, 110])
        self.assertFalse(full[160, 110])
        self.assertIsNone(layout([self.view] * 10))

    def test_require_intact_peer_and_unique_change(self):
        def net(x):
            return torch.tensor([[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [10.0, 0.0, 0.0]])

        score, _ = infer(net, [self.view], self.params, 150)
        self.assertGreater(score, 0.95)
        self.assertIsNone(infer(net, [self.view, self.view], self.params, 150))
        self.assertIsNone(infer(net, [self.view], self.params, 230))

    def test_mirror(self):
        im = np.zeros((160, 320, 3), np.uint8)
        im[55:105, 245:268, 2] = 235
        view = align(im, ((270, 80), (53, 56), 0), 1)
        self.assertGreater(profiles(view, self.params)[:, -12:].mean(), 200)

    def test_replay(self):
        record = {
            "layout": self.params,
            "limit": 150.0,
            "turn": 0,
            "rate": 1,
            "images": {"k": [0.99, 90, [[80, 200], [67, 78]]]},
        }
        base = {"k": (90, [[80, 850]])}
        self.assertEqual(extend(base, record)["k"][1], [[80, 850], [80, 200], [67, 78]])
        record["images"]["k"][0] = 0.8
        self.assertEqual(extend(base, record)["k"][1][-1], [80, 200])
        record["images"]["k"][2][1] = [99, 100]
        with self.assertRaises(ValueError):
            extend(base, record)
