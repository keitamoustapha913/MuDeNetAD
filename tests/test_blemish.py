import unittest

import numpy as np
import torch

from normal_parts.blemish import (
    choose,
    corrupt,
    evaluate,
    learn,
    limits_from,
    options,
    outline,
    peaks,
    region,
    texture,
)
from normal_parts.blemish_results import compare


class TestBlemish(unittest.TestCase):
    def setUp(self):
        self.im = np.full((104, 180, 3), 200, "B")
        self.im[10:94, 10:80] = [20, 95, 190]
        self.im[10:94, 100:170] = [20, 90, 175]
        self.im[10:94:2, 100:170] = [40, 195, 245]
        self.train = np.stack([self.im] * 8)

    def test_select_smoother_material(self):
        mask = region(self.train)
        self.assertTrue(mask[50, 40])
        self.assertFalse(mask[50, 130])
        self.assertIsNone(region(self.train[:, :, :90]))

    def test_corruption(self):
        a = self.im[:80, :80].copy()
        patch, t = corrupt(a, self.im[:80, 90:170], np.random.default_rng(42))
        self.assertTrue(t.any())
        self.assertTrue((patch != a).any())
        self.assertTrue(((t >= 0) & (t <= 1)).all())

    def test_fit_and_calibrate(self):
        state = torch.random.get_rng_state()
        mask = region(self.train)
        net = learn(self.train, mask, 7, steps=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        field, layers, sl = evaluate(net, mask, self.im)
        self.assertEqual(field.shape, mask[sl].shape)
        limits = limits_from([peaks(layers)])
        self.assertEqual(options(field, layers, limits), {})
        with self.assertRaises(ValueError):
            limits_from([])

    def test_downweight_straight_edge(self):
        im = self.im.copy()
        im[:, :80] = [10, 40, 120]
        im[:, 80:] = [40, 100, 255]
        edge = texture(im)
        y, x = np.indices(im.shape[:2])
        check = im[y, ((x // 4 + y // 4) % 2) * 80]
        self.assertLess(float(edge.max()), float(texture(check).mean()))

    def test_outline(self):
        layer = np.zeros((32, 32), "f")
        layer[3:7, 3:7] = 1
        layer[18:23, 18:23] = 2
        support = outline(layer, layer.argmax(), 0)
        self.assertFalse(support[5, 5])
        self.assertTrue(support[20, 20])
        self.assertFalse(outline(layer, 0, 0).any())

    def test_protect_prior(self):
        sizes = {"combined": 200}
        self.assertEqual(choose(sizes, 0, set()), "combined")
        self.assertIsNone(choose(sizes, 300, set()))
        self.assertEqual(choose(sizes, 300, {300}), "combined")
        self.assertIsNone(choose({"combined": 10000}, 7500, set()))

    def test_missing_candidate(self):
        rows = {"a": {"b": [10, 0, 0]}}
        rec = {"images": {"b": [10, [1] * 12, {}]}, "cal": [[0] * 12]}
        with self.assertRaises(ValueError):
            compare(rows, {"a": rec}, {"a": rec})
