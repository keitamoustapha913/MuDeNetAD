import unittest

import numpy as np
import torch

from boundary_affinity import band, features, proposals, sample, train
from boundary_affinity_check import summarize


class Flip(torch.nn.Module):
    def forward(self, x):
        return 10 - 20 * x[:, :1]


class AffinityTests(unittest.TestCase):
    def test_local_and_separate_edits(self):
        image = np.zeros((80, 80, 3), "B")
        prior = np.zeros((80, 80), bool)
        prior[:40, :40] = True
        masks = proposals(Flip(), image, prior)
        edge = band(prior)
        self.assertTrue(np.isfinite(features(image, prior, edge)).all())
        np.testing.assert_array_equal(masks["both"], prior ^ edge)
        np.testing.assert_array_equal(masks["add"], prior | edge)
        np.testing.assert_array_equal(masks["trim"], prior & ~edge)
        prior[:] = False
        self.assertFalse(any(m.any() for m in proposals(Flip(), image, prior).values()))
        prior[0, 0] = True
        self.assertTrue(proposals(Flip(), image, prior)["trim"].any())

    def test_repeated_fits(self):
        rng = np.random.default_rng(42)
        image = rng.integers(256, size=(64, 64, 3), dtype="B")
        rows = sample(image, rng)
        self.assertEqual(rows[0].shape, (len(rows[1]), 31))
        before = torch.random.get_rng_state()
        a, b = [train(rows, 7, steps=3) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for x, y in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_audit(self):
        key = "structural_anomalies/x"
        lines = [
            "p good/1 0 0 0 0 0",
            "p logical_anomalies/x 4 3 3 3 3",
            f"p {key} 6 3 6 3 6",
        ]
        changes = {m: [6, 4, 5] for m in ("add", "trim", "both", "confident", "strict")}
        rows = ["p", 42, {key: changes}]
        result = summarize(rows, lines)[3]
        self.assertEqual(result["both"][1]["structural_anomalies"], [0, 1])
        changes["both"] = [6, 0, 0]
        with self.assertRaisesRegex(ValueError, "alarm"):
            summarize(rows, lines)

    def test_confidence_and_shape_controls(self):
        from boundary_trim import geometry

        x = np.ones((3, 31), "f")
        self.assertEqual(np.flatnonzero(geometry(x)[0]).tolist(), [0, 1, 11, 21])
        self.assertTrue(x.all())
        methods = ("trim", "trim80", "trim95", "trim99")
        im = np.zeros((80, 80, 3), "B")
        m = np.zeros((80, 80), bool)
        m[10:30, 10:30] = True

        class Low(torch.nn.Module):
            def forward(self, x):
                return torch.full_like(x[:, :1], -2.0)

        out = proposals(Low(), im, m, methods=methods)
        self.assertLess(out["trim80"].sum(), m.sum())
        np.testing.assert_array_equal(out["trim95"], m)
        for mask in out.values():
            self.assertFalse((mask & ~m).any())
