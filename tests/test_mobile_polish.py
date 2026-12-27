import unittest

import numpy as np
import torch

from normal_parts.mobile_polish import choose, corrupt, learn, predict, proposals
from normal_parts.mobile_polish_results import replay


class MobilePolishTest(unittest.TestCase):
    def test_synthetic_outline(self):
        target = np.zeros((72, 72), "f")
        target[12:56, 18:49] = 1
        a = corrupt(target, np.random.default_rng(42))
        b = corrupt(target, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a != target).any())

    def test_real_patch_training_and_inference(self):
        im = np.full((150, 170, 3), 40, "B")
        im[50:86, 65:94] = 190
        prior = np.zeros(im.shape[:2], bool)
        prior[45:90, 60:96] = True
        state = torch.random.get_rng_state()
        net = learn([im], np.ones_like(prior), 7, steps=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        opts = proposals(net, im, prior)
        self.assertFalse((opts["trim"] & ~prior).any())
        self.assertFalse((opts["colour"] & ~opts["protected"]).any())
        self.assertIs(predict(net, im, prior, "unknown"), prior)
        empty = np.zeros_like(prior)
        self.assertIs(predict(net, im, empty, "net"), empty)

    def test_spill_and_erosion(self):
        sizes = {
            "before": 100,
            "inside": 70,
            "colour": 80,
            "trim": 88,
            "neural": 78,
            "protected": 82,
        }
        self.assertEqual(choose(sizes, "net"), "trim")
        self.assertEqual(choose(sizes, "copy"), "colour")
        sizes.update(inside=60, colour=62)
        self.assertEqual(choose(sizes, "net"), "before")
        sizes.update(neural=55)
        self.assertEqual(choose(sizes, "net"), "colour")

    def test_verify_source_and_original(self):
        rows = {"a": {"k": [100, 74, 90]}}
        opts = {
            k: [75, 88] for k in ("inside", "trim", "colour", "neural", "protected")
        }
        opts["before"] = [74, 90]
        data = {"a": {"k": [100, "net", opts]}}
        selected = {"a": {"k": "net"}}
        self.assertEqual(replay(rows, data, selected)["a"]["k"], [100, 75, 88])
        with self.assertRaises(ValueError):
            replay(rows, data, {"a": {"k": "copy"}})
        opts["before"] = [73, 90]
        with self.assertRaises(ValueError):
            replay(rows, data, selected)
