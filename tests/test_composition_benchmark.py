"""Verify the four optional changes together against their separate controls."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize


def read(name):
    path = Path(__file__).resolve().parents[1] / f"normal_parts_{name}_results.json"
    return json.loads(path.read_text())


class TestCompositionBenchmark(unittest.TestCase):
    def test_shared_settings_reproduce_individual_experiments(self):
        base = read("contrast_benchmark")
        data = read("composition_benchmark")
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(
            data["options"],
            dict(
                base["options"],
                learn_displacement=True,
                learn_traces=True,
                complete_ends=True,
                check_spare=True,
            ),
        )
        controls = base["runs"].copy()
        for experiment in ("material_trace", "end_completion", "spare_component"):
            controls.update(read(experiment)["runs"])
        self.assertEqual(controls.keys(), data["runs"].keys())
        self.assertEqual(sum(m["test_images"] for m in data["summary"].values()), 1568)
        for product, runs in data["runs"].items():
            self.assertEqual(set(runs), {"42", "7"})
            for seed, record in runs.items():
                with self.subTest(product=product, seed=seed):
                    for key in ("counts", "png_sha256", "results"):
                        self.assertEqual(record[key], controls[product][seed][key])
                    self.assertTrue(
                        all(m["passed"] for m in record["results"].values())
                    )
                    self.assertEqual(
                        record["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
