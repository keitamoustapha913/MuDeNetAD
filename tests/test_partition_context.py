import itertools
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.logical_scan_results import summarize
from normal_parts.material_balance import MaterialBalance, boundaries
from normal_parts.material_partition import spread
from normal_parts.partition_context import replace_area
from normal_parts.partition_context_results import baseline, replay
from normal_parts.scene_balance import ConditionalGrid, SceneBalance, exchange, splits


def samples(n, ys, xs, seed):
    rng = np.random.default_rng(seed)
    data = np.uint8(rng.integers(10, 30, (n, 96, 96, 3)))
    for im in data:
        for i in ys[1:-1]:
            im[i - 1 : i + 1, :] = 150
        for j in xs[1:-1]:
            im[:, j - 1 : j + 1] = 150
        for y, Y in itertools.pairwise(ys):
            for x, X in itertools.pairwise(xs):
                a = rng.integers(y + 1, Y - 7)
                b = rng.integers(x + 1, X - 7)
                im[a : a + 7, b : b + 7] = [170, 230, 30]
    return data


class PartitionTests(unittest.TestCase):
    def test_move_mass_without_changing_partition(self):
        for ys, xs in [
            ([0, 44, 96], [0, 22, 47, 70, 96]),
            ([0, 25, 55, 96], [0, 40, 96]),
        ]:
            train = samples(128, ys, xs, 21)
            for seed in [42, 7]:
                model = MaterialBalance.learn(train, seed, steps=80)
                a = model.response(train)
                for axis, edges in ((2, ys), (1, xs)):
                    found = boundaries(a, axis, consolidate=True)
                    self.assertEqual(len(found), len(edges) - 2)
                    np.testing.assert_allclose(found, edges[1:-1], atol=1)

    def test_constant_scene(self):
        x = np.ones((20, 32, 32))
        self.assertEqual(boundaries(x, 2, consolidate=True), [])
        self.assertTrue(np.isinf(spread(x, [(0, 32, 0, 32)])[0]))

    def test_contributions(self):
        data = torch.randn((12, 4, 4, 6))
        net = SceneBalance.learn(data, 42, steps=2)
        score, terms = net.measure(data)
        torch.testing.assert_close(score, terms.sum((1, 2)))
        mixed = exchange(data, splits(len(data), 4))
        self.assertTrue(((mixed == data) | (mixed == data.roll(1, 0))).all())

    def test_prediction_excludes_entire_query(self):
        train = torch.randn((35, 4, 4, 6))
        model = ConditionalGrid.learn(train)
        before = model.predict(train)[:, 2, 1].clone()
        train[:, 2, 1] += 5
        torch.testing.assert_close(model.predict(train)[:, 2, 1], before)

    def test_area_decision(self):
        self.assertFalse(replace_area(200, 20, 100))
        self.assertFalse(replace_area(201, 0, 100))
        self.assertFalse(replace_area(201, 205, 100))
        self.assertTrue(replace_area(201, 180, 100))

    def test_audit(self):
        root = Path(__file__).resolve().parents[1]
        data = json.loads(
            (root / "normal_parts_partition_context_results.json").read_text()
        )
        previous = baseline(root)
        self.assertEqual(previous.keys(), data.keys())
        for product, pairs in previous.items():
            for seed, rows in pairs.items():
                record = data[product][seed]
                for ctrl in record["mass"].values():
                    for method in ctrl["controls"].values():
                        t, h, p = method["pixels"]
                        self.assertAlmostEqual(method["dice"], 200 * h / (t + p))
                part = record["partition"]
                if product != "pushpins":
                    self.assertIsNone(part)
                    continue
                self.assertEqual(part["fit"]["rows"], [35, 63])
                self.assertEqual(part["fit"]["cols"], [21, 39, 57, 75])
                counts = {
                    key: [v[0], *part["counts"].get(key, [0, 0])]
                    for key, v in rows.items()
                }
                self.assertEqual(summarize(counts), part["reports"]["both_peer"])
                options = replay(
                    rows, counts, part["fit"]["mass_fraction"] * part["area"]
                )
                self.assertEqual(part["assembly"], options)
                before = options["prior"]["report"]
                final = options["two"]["report"]
                self.assertEqual(
                    before["structural_anomalies"], final["structural_anomalies"]
                )
                for key in ("logical_anomalies", "combined"):
                    for metric in ("dice", "mean"):
                        self.assertGreater(final[key][metric], before[key][metric])
