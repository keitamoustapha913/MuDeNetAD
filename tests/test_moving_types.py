import json
import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts.mobile_scan_results import summary
from normal_parts.moving_types import classify, discover, embed


class TestMovingTypes(unittest.TestCase):
    def test_constant_tile(self):
        z = embed(np.zeros((8, 48, 48), np.uint8), 4)
        self.assertEqual(z.shape, (2, 4, 16, 16))
        self.assertFalse(z.any())

    def test_unordered_type_discovery(self):
        rng = np.random.default_rng(42)
        data = rng.normal(100, 5, (48, 2, 48, 48))
        data[:, 0, 10:38, 10:38] += 100
        data[:, 1, 10:38, 10:38] -= 90
        data[::2] = data[::2, ::-1].copy()
        x = embed(data, 2)
        with torch.random.fork_rng(devices=[]):
            net, expected, _, _ = discover(x[:32], x[32:], 42)
        np.testing.assert_array_equal(expected, [1, 1])
        a, b, c = classify(net, x)
        np.testing.assert_array_equal(b, np.ones((48, 2)))
        self.assertGreater(c.min(), 0.9)
        swapped = classify(net, x.flip(1).rot90(1, (-1, -2)))[0]
        np.testing.assert_array_equal(swapped, a[:, ::-1])
        duplicate = classify(net, x[:, [0, 0]])[1]
        self.assertTrue((duplicate.max(1) == 2).all())

    def test_archive(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "normal_parts_mobile_scan_results.json"
        )
        records = json.loads(path.read_text())
        for record in records["screw_bag"].values():
            stats = record["types"]
            self.assertEqual(stats["expected"], [2, 2])
            self.assertGreater(stats["valid"], stats["shuffled_max"])
            results = summary(record)
            self.assertGreater(results["count"]["dice"], results["mobile"]["dice"])
            self.assertGreater(results["inventory"]["dice"], results["count"]["dice"])
            self.assertGreater(
                results["extended"]["mean"], results["inventory"]["mean"]
            )
            self.assertLess(
                results["inventory"]["clean"], results["unverified"]["clean"]
            )
            self.assertLess(
                results["inventory"]["structural"], results["unverified"]["structural"]
            )
            self.assertGreater(results["extended"]["dice"], 80)
            for row in record["images"].values():
                if row["inventory"][1]:
                    self.assertEqual(row["inventory"], row["extended"])
