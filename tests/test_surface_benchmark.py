"""Verify the joint configuration against all earlier individual experiments."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize


def read(name):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / f"normal_parts_{name}_results.json"
        ).read_text()
    )


class SurfaceBenchmarkTests(unittest.TestCase):
    def test_full_refits_and_repeatability(self):
        data = read("surface_benchmark")
        base = read("relationship_benchmark")
        self.assertEqual(
            data["options"],
            {
                **base["options"],
                "learn_rings": True,
                "rank_frames": True,
                "learn_continuation": True,
                "learn_stripes": True,
            },
        )
        self.assertEqual(data["summary"], summarize(data["runs"]))
        expected = {
            "juice_bottle": "frame_rank",
            "breakfast_box": "stripe",
            "screw_bag": "continuation",
            "pushpins": "relationship_benchmark",
            "splicing_connectors": "relationship_benchmark",
        }
        self.assertEqual(set(data["runs"]), set(expected))
        self.assertEqual(sum(m["test_images"] for m in data["summary"].values()), 1568)
        self.assertEqual(
            sum(m["defective_images"] for m in data["summary"].values()), 993
        )
        self.assertEqual(
            sum(len(m["missed_at_every_seed"]) for m in data["summary"].values()), 27
        )
        for product, records in data["runs"].items():
            reference = read(expected[product])["runs"][product]
            self.assertEqual(set(records), {"42", "7"})
            for seed, r in records.items():
                with self.subTest(product=product, seed=seed):
                    for key in ("counts", "png_sha256", "results"):
                        self.assertEqual(r[key], reference[seed][key])
                    old = base["runs"][product][seed]
                    for group, m in r["results"].items():
                        self.assertTrue(m["passed"])
                        for metric in ("dice", "macro_anomaly_dice"):
                            self.assertGreaterEqual(
                                m[metric], old["results"][group][metric]
                            )
                    self.assertEqual(
                        r["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
                    self.assertEqual(
                        {k: v for k, v in r["counts"].items() if k.startswith("good/")},
                        {
                            k: v
                            for k, v in old["counts"].items()
                            if k.startswith("good/")
                        },
                    )
            self.assertFalse(
                any(
                    k.startswith("logical_anomalies/")
                    for k in data["summary"][product]["below_half_at_every_seed"]
                )
            )
