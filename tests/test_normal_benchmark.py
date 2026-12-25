import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from normal_parts.benchmark import FEATURES, OPTIONS, run, summarize


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = Path(__file__).resolve().parents[1]
        cls.previous = json.loads(
            (base / "normal_parts_unified_results.json").read_text()
        )["runs"]

    def test_baseline_misses_and_denominator(self):
        summary = summarize(self.previous)
        self.assertEqual(sum(r["test_images"] for r in summary.values()), 1568)
        self.assertEqual(sum(r["defective_images"] for r in summary.values()), 993)
        self.assertEqual(
            sum(len(r["missed_at_every_seed"]) for r in summary.values()), 40
        )
        for record in summary.values():
            self.assertTrue(
                set(record["missed_at_every_seed"])
                <= set(record["below_half_at_every_seed"])
            )

    def test_reject_incomplete_runs(self):
        partial = deepcopy(self.previous)
        partial["screw_bag"].pop("7")
        with self.assertRaisesRegex(ValueError, "Incomplete seeds"):
            summarize(partial)
        for seed in ["42", "7"]:
            rows = deepcopy(self.previous["juice_bottle"])
            rows[seed]["counts"]["logical_anomalies/098"][2] += 1
            with self.assertRaises(ValueError):
                summarize({"test": rows})

    def test_reject_incorrect_macro_or_threshold(self):
        for key in ["macro_anomaly_dice", "passed", "zero_overlap"]:
            rows = deepcopy(self.previous["juice_bottle"])
            result = rows["42"]["results"]["combined"]
            result[key] = not result[key] if key == "passed" else result[key] + 1
            with self.assertRaisesRegex(ValueError, "Metric mismatch"):
                summarize({"test": rows})

    def test_same_configuration_for_anonymous_directories(self):
        def fake(root, seed, **options):
            self.assertEqual(options, FEATURES)
            return {
                "options": {**OPTIONS, **options},
                **self.previous["screw_bag"][str(seed)],
            }

        roots = [Path("sample-a"), Path("sample-b")]
        with patch("normal_parts.benchmark.evaluate", side_effect=fake) as evaluate:
            archive = run(roots, [42, 7])
        self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(archive["runs"]["sample-a"], archive["runs"]["sample-b"])
        with self.assertRaises(ValueError):
            run(roots, [7, 7])
        with self.assertRaises(ValueError):
            run([roots[0], Path("other/sample-a")], [42])

    def test_latest_archive_and_evidence(self):
        base = Path(__file__).resolve().parents[1]
        data = json.loads((base / "normal_parts_benchmark_results.json").read_text())
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(data["options"], {**OPTIONS, **FEATURES})
        self.assertEqual(data["runs"].keys(), self.previous.keys())
        self.assertEqual(
            sum(len(s["missed_at_every_seed"]) for s in data["summary"].values()), 32
        )
        comparisons = {
            "juice_bottle": ("region", "runs"),
            "splicing_connectors": ("join", "runs"),
            "screw_bag": ("direction", "runs"),
            "pushpins": ("layout", "surplus"),
        }
        for product, runs in data["runs"].items():
            self.assertEqual(set(runs), {"42", "7"})
            if product in comparisons:
                filename, field = comparisons[product]
                evidence = json.loads(
                    (base / f"normal_parts_{filename}_results.json").read_text()
                )[field]
            else:
                evidence = self.previous[product]
            for seed, r in runs.items():
                previous = self.previous[product][seed]
                checks = evidence[seed]
                counts = previous["counts"].copy()
                for key, (old, new, _) in checks.get("changes", {}).items():
                    self.assertEqual(counts[key], old)
                    self.assertEqual(old[2], new[2])
                    counts[key] = new
                self.assertEqual(r["counts"], counts)
                self.assertEqual(r["png_sha256"], checks["png_sha256"])
                self.assertEqual(r["results"], checks["results"])
                self.assertTrue(all(v["passed"] for v in r["results"].values()))
                if product == "screw_bag":
                    self.assertEqual(
                        r["results"]["logical_anomalies"]["zero_overlap"], 0
                    )
                    self.assertEqual(checks["baseline_sha256"], previous["png_sha256"])
                    controls = checks["controls"]
                    self.assertEqual(
                        checks["changes"].keys(), controls["targets"].keys()
                    )
                    for key, diagnostic in controls["targets"].items():
                        self.assertEqual(diagnostic["predicted_counts"], counts[key])
                    probe = controls["primary"]["probe"]["shortened"]
                    self.assertGreater(
                        probe["learned"]["correct_shortening_proposal"],
                        probe["original"]["correct_shortening_proposal"],
                    )
