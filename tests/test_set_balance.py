import unittest

import numpy as np
import torch

from normal_parts.set_balance import BalanceNet, removals, resolve, score


class SetBalanceTests(unittest.TestCase):
    def test_removal_keeps_ambiguity(self):
        normal = np.array([[-1, -1, 1, 1], [-1, 1, 1, -1]])
        values = np.array([1, -1, 1, 1, -1])
        np.testing.assert_array_equal(removals(normal, values), [0, 2, 0, 0, 2])
        order = [2, 0, 3, 4, 1]
        np.testing.assert_array_equal(
            removals(normal, values[order]), removals(normal, values)[order]
        )

    def test_novelty_requires_a_valid_removal(self):
        costs = np.array([0.1, 0.2, 2.1])
        np.testing.assert_array_equal(
            resolve(costs, 1, np.array([2, 0, 0]), 1), [True, False, False]
        )
        for distance in ([0, 0, 2], [2, 2, 0], [0, 0, 0]):
            np.testing.assert_array_equal(
                resolve(costs, 1, np.array(distance), 1), [True, True, False]
            )

    def test_measurement_disregards_order_and_quarter_turns(self):
        torch.manual_seed(7)
        model = BalanceNet(16)
        x = torch.randn(5, 3, 4, 4)
        own = model.measure(x)
        changed = model.measure(x[:, [2, 0, 1]].rot90(1, (-1, -2)))
        np.testing.assert_allclose(own[:, [2, 0, 1]], changed, atol=1e-6)
        np.testing.assert_allclose(score(own, own), score(own, changed), atol=1e-5)

    def test_learn_inventory_without_types_or_coordinates(self):
        rng = np.random.default_rng(42)
        shape = np.ones((8, 8), "f")
        shape[2:6, 2:6] = -1

        def data(n):
            x = (
                np.stack([rng.permutation([-1, -1, 1, 1]) for _ in range(n)])[
                    :, :, None, None
                ]
                * shape
            )
            return torch.tensor(x + rng.normal(0, 0.15, x.shape), dtype=torch.float32)

        train = data(100)
        model = BalanceNet.learn(train, 42, steps=160)
        reference = model.measure(train)
        held = data(24)
        altered = held.clone()
        altered[:, 0] *= -1
        self.assertGreater(reference.std(), 0.5)
        self.assertLess(
            score(reference, model.measure(held)).max(),
            score(reference, model.measure(altered)).min(),
        )


class BalanceArchiveTests(unittest.TestCase):
    def test_decisions_and_counts(self):
        import json
        from pathlib import Path

        from normal_parts.logical_scan_results import summarize
        from normal_parts.set_balance_replay import replay

        root = Path(__file__).resolve().parents[1]
        previous = json.loads(
            (root / "normal_parts_mobile_scan_results.json").read_text()
        )["screw_bag"]
        archive = json.loads(
            (root / "normal_parts_set_balance_results.json").read_text()
        )
        self.assertEqual(archive.keys(), previous.keys())
        for seed, run in archive.items():
            prior = previous[seed]["images"]
            self.assertEqual(run["images"].keys(), prior.keys())
            self.assertTrue(run["accepted"])
            for mode, value in run["replay"].items():
                self.assertEqual(value, replay(run, prior, mode))
            for name, report in run["reports"].items():
                rows = {}
                for key, (t, masks) in run["images"].items():
                    self.assertEqual(t, prior[key]["truth"])
                    h, p = masks.get(name, [0, 0])
                    self.assertTrue(0 <= h <= min(p, t))
                    rows[key] = [t, h, p]
                    if (
                        name in ("restore", "best", "all", "novel")
                        and "normal" in masks
                    ):
                        self.assertEqual(masks[name], masks["normal"])
                    if name in ("best", "restore", "novel") and p:
                        u, v = masks["all"]
                        self.assertLessEqual(h, u)
                        self.assertLessEqual(p - h, v - u)
                self.assertEqual(summarize(rows), report)
            new = {
                k
                for k, (_, m) in run["images"].items()
                if "normal" in m and "count" not in m
            }
            old = {
                k for k, m in prior.items() if m["inventory"][1] and not m["count"][1]
            }
            self.assertEqual(new, old)
            self.assertGreater(
                run["validation"]["normal"]["shuffled_spread"],
                run["validation"]["normal"]["spread"],
            )
