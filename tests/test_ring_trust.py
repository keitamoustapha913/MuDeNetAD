import unittest

import numpy as np
import torch

from normal_parts.ring_trust import fit, transfer
from normal_parts.ring_trust_results import audit


class RingTrustTests(unittest.TestCase):
    def test_synthetic_mask(self):
        im = np.random.default_rng(42).integers(256, size=(148, 172, 3), dtype=np.uint8)
        original = im.copy()
        changed, mask = transfer(im, np.random.default_rng(7))
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(im, original)
        np.testing.assert_array_equal(changed[~mask], im[~mask])
        self.assertGreater((im[mask] != changed[mask]).mean(), 0.95)

    def test_fit(self):
        x = np.ones(54, dtype="f")
        rows = [(x, 0.0), (-x, 0.8)] * 10
        state = torch.get_rng_state()
        mu, scale, net = fit(rows, 13)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        with torch.no_grad():
            p = net((torch.from_numpy(np.stack([x, -x])) - mu) / scale).sigmoid()
        self.assertLess(float(p[0]), 0.1)
        self.assertAlmostEqual(float(p[1]), 0.8, delta=0.1)

    def test_audit(self):
        old = {"photo": [10, 0, 9]}
        r = {"limits": [4, 0.1], "images": {"photo": [10, {"24min": [5, 8]}, 5, 0.7]}}
        audit(r, old)
        for i, bad in enumerate([8, {}, 4, float("nan")]):
            row = r["images"]["photo"].copy()
            row[i] = bad
            with self.assertRaises(ValueError):
                audit({**r, "images": {"photo": row}}, old)
