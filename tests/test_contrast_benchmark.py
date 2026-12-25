"""Recount the five-product benchmark and the separate end completion trial."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize
from normal_parts.dice_margin import assess


def read(name):
    path = Path(__file__).resolve().parents[1] / f"normal_parts_{name}_results.json"
    return json.loads(path.read_text())


class TestContrastBenchmark(unittest.TestCase):
    def test_five_product_refits(self):
        base = read("integrated_benchmark")
        boxes = read("contrast_surface")
        data = read("contrast_benchmark")
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(data["options"], boxes["options"])
        self.assertEqual(data["runs"].keys(), base["runs"].keys())
        self.assertEqual(sum(m["test_images"] for m in data["summary"].values()), 1568)
        self.assertEqual(
            sum(len(m["missed_at_every_seed"]) for m in data["summary"].values()), 19
        )
        for product, records in data["runs"].items():
            reference = boxes if product == "breakfast_box" else base
            self.assertEqual(set(records), {"42", "7"})
            for seed, record in records.items():
                with self.subTest(product=product, seed=seed):
                    for key in ("counts", "png_sha256", "results"):
                        self.assertEqual(
                            record[key], reference["runs"][product][seed][key]
                        )
                    for metrics in record["results"].values():
                        self.assertTrue(metrics["passed"])
                    self.assertEqual(
                        record["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
                    self.assertEqual(
                        bool(record["contrast_surface"]), product == "breakfast_box"
                    )

    def test_end_refits(self):
        before = read("contrast_benchmark")
        after = read("end_completion")
        self.assertEqual(after["summary"], summarize(after["runs"]))
        self.assertEqual(after["options"], {**before["options"], "complete_ends": True})
        margins = [assess(data["runs"])["pushpins"] for data in (before, after)]
        keys = {f"structural_anomalies/{n}" for n in ("005", "011", "024")}
        for seed in ("42", "7"):
            original = before["runs"]["pushpins"][seed]
            updated = after["runs"]["pushpins"][seed]
            controls = after["controls"][seed]
            self.assertEqual(updated["end_completion"], controls["training_ends"])
            self.assertEqual(controls["images"], updated["test_images"])
            held = controls["validation"]
            for method in ("mean_shape", "by_side", "permuted"):
                self.assertGreater(held["learned"], held[method])
            changes = {
                k for k, v in updated["counts"].items() if original["counts"][k] != v
            }
            self.assertEqual(changes, keys)
            for key in keys:
                proposal = controls["counts"][key]
                self.assertEqual(updated["counts"][key], proposal["learned"])
                self.assertEqual(original["counts"][key], proposal["original"])
                h, p, t = proposal["learned"]
                a, b, c = proposal["original"]
                self.assertGreater(h / (p + t), a / (b + c))
            old, new = [m[seed]["structural_anomalies"] for m in margins]
            self.assertGreater(
                new["extra_false_pixels_to_fail"], old["extra_false_pixels_to_fail"]
            )
            self.assertTrue(old["single_omissions_to_fail"])
            self.assertFalse(new["single_omissions_to_fail"])
