"""Recount all five products and compare to the preceding fixed configuration."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import FEATURES, summarize
from normal_parts.unified import OPTIONS


class RelationshipBenchmarkTests(unittest.TestCase):
    def test_refits(self):
        def read(name):
            path = (
                Path(__file__).resolve().parents[1]
                / f"normal_parts_{name}_results.json"
            )
            return json.loads(path.read_text())

        data = read("relationship_benchmark")
        base = read("view_benchmark")
        mixture = read("mixture")
        sections = read("section")
        self.assertEqual(
            data["options"],
            {
                **OPTIONS,
                **FEATURES,
                "predict_views": True,
                "conflict_pixels": True,
                "cross_fit_links": True,
                "learn_mixtures": True,
                "learn_sections": True,
                "check_attachments": True,
            },
        )
        runs = data["runs"]
        self.assertEqual(data["summary"], summarize(runs))
        self.assertEqual(
            set(runs),
            {
                "juice_bottle",
                "breakfast_box",
                "screw_bag",
                "pushpins",
                "splicing_connectors",
            },
        )
        self.assertEqual(sum(r["test_images"] for r in data["summary"].values()), 1568)
        self.assertEqual(
            sum(len(r["missed_at_every_seed"]) for r in data["summary"].values()), 29
        )
        for product, records in runs.items():
            self.assertEqual(set(records), {"42", "7"})
            for seed, r in records.items():
                with self.subTest(product=product, seed=seed):
                    old = base["runs"][product][seed]
                    self.assertTrue(all(m["passed"] for m in r["results"].values()))
                    self.assertEqual(
                        r["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
                    self.assertEqual(set(r["counts"]), set(old["counts"]))
                    expected = set()
                    if product == "breakfast_box":
                        self.assertEqual(r, mixture["runs"][product][seed])
                        if seed == "42":
                            expected.add("logical_anomalies/006")
                    if product == "splicing_connectors":
                        expected.update(
                            f"structural_anomalies/{j:03}" for j in (1, 4, 10)
                        )
                        self.assertEqual(
                            r["results"]["structural_anomalies"],
                            sections["runs"][product][seed]["results"][
                                "structural_anomalies"
                            ],
                        )
                        if seed == "7":
                            expected.add("logical_anomalies/093")
                    actual = {
                        k for k, v in r["counts"].items() if v != old["counts"][k]
                    }
                    self.assertEqual(actual, expected)
                    if not actual:
                        self.assertEqual(r["png_sha256"], old["png_sha256"])
                    for key in actual:
                        h, p, t = r["counts"][key]
                        self.assertEqual(old["counts"][key], [0, 0, t])
                        self.assertGreater(2 * h / (p + t), 0.5)
