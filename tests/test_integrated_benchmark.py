"""Verify every map digest and every pooled result in the common configuration."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize


def read(name):
    path = Path(__file__).resolve().parents[1] / f"normal_parts_{name}_results.json"
    return json.loads(path.read_text())


class IntegratedBenchmarkTests(unittest.TestCase):
    def test_identical_to_separate_refits(self):
        data = read("integrated_benchmark")
        base = read("surface_benchmark")
        self.assertEqual(
            data["options"],
            {
                **base["options"],
                "learn_tails": True,
                "learn_outline": True,
                "learn_registered_color": True,
            },
        )
        self.assertEqual(data["summary"], summarize(data["runs"]))
        expected = {
            "juice_bottle": "surface_benchmark",
            "breakfast_box": "material_tail",
            "screw_bag": "outline",
            "pushpins": "surface_benchmark",
            "splicing_connectors": "registered_color",
        }
        self.assertEqual(set(data["runs"]), set(expected))
        self.assertEqual(sum(m["test_images"] for m in data["summary"].values()), 1568)
        self.assertEqual(
            sum(len(m["missed_at_every_seed"]) for m in data["summary"].values()), 23
        )
        for product, records in data["runs"].items():
            reference = read(expected[product])["runs"][product]
            self.assertEqual(set(records), {"42", "7"})
            for seed, record in records.items():
                with self.subTest(product=product, seed=seed):
                    for key in ("counts", "png_sha256", "results"):
                        self.assertEqual(record[key], reference[seed][key])
                    for metrics in record["results"].values():
                        self.assertTrue(metrics["passed"])
                    self.assertEqual(
                        record["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
                    previous = base["runs"][product][seed]
                    for key, counts in previous["counts"].items():
                        if not key.startswith("structural_anomalies/"):
                            self.assertEqual(record["counts"][key], counts)


class LearnedZoneTests(unittest.TestCase):
    def test_learned_counts_preserve_full_detector_maps(self):
        data = read("zone_count")
        base = read("integrated_benchmark")
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(
            data["options"], {**base["options"], "learn_zone_counts": True}
        )
        self.assertEqual(set(data["runs"]), {"pushpins"})
        for seed in ("42", "7"):
            record = data["runs"]["pushpins"][seed]
            self.assertTrue(record["zone_counts"])
            for key in ("counts", "png_sha256", "results"):
                self.assertEqual(record[key], base["runs"]["pushpins"][seed][key])
            controls = data["controls"][seed]
            self.assertEqual(controls["1.0"]["changed"], 0)
            for view in controls.values():
                for label in ("network", "area"):
                    row = view[label]
                    self.assertAlmostEqual(
                        row["dice"],
                        2 * row["hits"] / (row["predicted"] + row["foreground"]),
                    )
                    self.assertEqual(
                        row["foreground"],
                        record["results"]["logical_anomalies"]["foreground"],
                    )
