import unittest

import torch

from normal_parts.shared_totals import (
    Reference,
    Totals,
    blocks,
    fit,
    flatten,
    loss,
    stability,
)


class SharedTotalsTest(unittest.TestCase):
    def test_grid(self):
        x = torch.arange(2048).reshape(1, 1024, 2)
        b = blocks(x)
        torch.testing.assert_close(b[0, 1, 0], x[0, 8])
        torch.testing.assert_close(b[0, 4, 0], x[0, 256])
        torch.testing.assert_close(flatten(b), x)

    def test_patch_sum(self):
        x = torch.randn(4, 1024, 6)
        model = Totals(6)
        ref = Reference(x)
        expected = model(ref.inputs(x).sum(2))
        actual = blocks(ref.maps(model, x)).sum(2)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)

    def test_conservation(self):
        x = torch.randn(32, 8, 2)
        balanced = torch.cat((x, -x), 1)
        damaged = balanced.clone()
        damaged[:, 8:] = damaged[:, 8:].roll(1, 0)
        self.assertLess(float(loss(balanced)), float(loss(damaged)))
        regions = balanced[:, :, None, :].expand(-1, -1, 64, -1)
        self.assertLess(float(stability(flatten(regions)).max()), 1e-8)

    def test_repeat(self):
        groups = [torch.randn(50, 16, 6)]
        state = torch.get_rng_state()
        first = fit(groups, 7, steps=4)
        second = fit(groups, 7, steps=4)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(first(groups[0]), second(groups[0]))

    def test_loss_budget(self):
        from normal_parts.shared_totals_report import error_budget

        items = {
            "logical_anomalies/a": [5, {}],
            "logical_anomalies/b": [5, {"test": [0, 1]}],
            "logical_anomalies/c": [5, {"test": [2, 3]}],
            "good/a": [0, {}],
        }
        n, silent, misplaced, gap = error_budget(items, "test")
        self.assertEqual((n, silent, misplaced), (3, 1, 1))
        self.assertAlmostEqual(gap, 50 / 3)

    def test_matched_reference(self):
        import numpy as np

        from normal_parts.shared_totals_report import budget, data, scores

        for seed in (42, 7):
            for experiment in ("ref", "reordered", "transfer"):
                rows, diag = data(seed, experiment)
                self.assertEqual(sum(map(len, rows.values())), 1568)
                if experiment != "transfer":
                    for d in diag.values():
                        self.assertLess(
                            np.mean(d["intact"][1]), np.mean(d["shuffled"][1])
                        )
                for method in ("intact_support1", "intact_support8", "intact_local8"):
                    n, s, m, g = budget(rows, method)
                    group = scores(rows, method)["all"]["logical_anomalies"]
                    self.assertEqual(n, 561)
                    self.assertEqual(n - s - m, group["overlap"])
                    self.assertAlmostEqual(100 - 100 * (s + m) / n - g, group["mean"])
