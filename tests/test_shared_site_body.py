import unittest

import numpy as np
import torch

from normal_parts.shared_site_body import erase, proposals, residuals, train
from normal_parts.shared_site_body_report import audit


class BodyTest(unittest.TestCase):
    def test_erasure_stays_in_component(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.zeros(48, 24, 24)
            x[:, 5:19, 10:21] = 1
            changed = erase(x)
        torch.testing.assert_close(x[::4], changed[::4])
        self.assertTrue((changed <= x).all())
        self.assertTrue((changed.sum((1, 2)) > 0).all())
        self.assertLess(float(changed.sum()), float(x.sum()))

    def test_repeat_and_mean(self):
        body = np.zeros((32, 32), "f")
        body[12:20, 6:26] = 1
        data = [(body, None, None)] * 4
        first = residuals(train(data, 7, 2), data)
        second = residuals(train(data, 7, 2), data)
        self.assertFalse(first["average"].any())
        np.testing.assert_array_equal(first["repair"], second["repair"])

    def test_mask_stages_are_nested(self):
        region = np.zeros((32, 32), bool)
        region[:, 3] = True
        body = np.zeros((32, 32), "f")
        body[8:24, 10:22] = 1
        gray = np.zeros((32, 32), "B")
        gray[14:18, :] = 255
        data = [(body, gray, np.eye(2, 3))]
        net = torch.nn.Linear(256, 32)
        with torch.no_grad():
            net.weight.zero_()
            net.bias.copy_(torch.arange(32) - 10.0)
        results = proposals(train(data, 7, 1), (net, region, np.ones(32)), data)
        a, b, c = [results[k][1] for k in ("region", "expected", "previous")]
        self.assertTrue((a >= b).all() and (b >= c).all())
        self.assertGreater(a.sum(), b.sum())
        self.assertGreater(b.sum(), c.sum())

    def test_bound_uses_best_single_candidate(self):
        truth = np.eye(2, dtype=bool)
        items = [(None, None, np.eye(2, 3))] * 2
        masks = np.zeros((2, 2, 2), "B")
        masks[0, 0, 0] = masks[1, 1, 1] = 1
        out = audit({"single": (None, masks)}, items, truth)
        self.assertAlmostEqual(out["single"], 200 / 3)
