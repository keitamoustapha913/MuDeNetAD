"""Reconcile isolated proposals, full PNG recounts and controlled overlays."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize


class TestFilmResults(unittest.TestCase):
    def test_frozen_classifier_and_changed_positions(self):
        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_composition_benchmark_results.json").read_text()
        )
        data = json.loads((root / "normal_parts_film_results.json").read_text())
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(
            data["options"],
            dict(baseline["options"], learn_film=True, recover_film=True),
        )
        before = baseline["runs"]["breakfast_box"]
        after = data["runs"]["breakfast_box"]
        self.assertEqual(set(after), {"42", "7"})
        summarize({"breakfast_box": data["uncorrected"]})
        for seed, record in after.items():
            previous = before[seed]
            raw = data["uncorrected"][seed]
            controls = data["controls"][seed]
            recovered = data["recovery"][seed]
            self.assertEqual(controls["images"], 275)
            self.assertEqual(set(recovered["original"]), set(previous["counts"]))
            self.assertEqual(record["recovered_film"], 1)
            self.assertEqual(record["film"], raw["film"])
            self.assertEqual(record["film"], controls["limits"])
            self.assertEqual(record["film"], data["synthetic"][seed]["limits"])
            self.assertEqual(record["film"], [recovered["limits"]])
            self.assertEqual(
                raw["counts"], {**previous["counts"], **controls["counts"]["joint"]}
            )
            changes = {
                k: v["learned"]["counts"]["joint"]
                for k, v in recovered["original"].items()
                if "joint" in v["learned"]["counts"]
            }
            self.assertEqual(set(changes), {"structural_anomalies/036"})
            self.assertEqual(record["counts"], {**previous["counts"], **changes})
            self.assertEqual(
                record["results"]["logical_anomalies"],
                previous["results"]["logical_anomalies"],
            )
            for metric in ("dice", "macro_anomaly_dice"):
                self.assertGreater(
                    record["results"]["structural_anomalies"][metric],
                    previous["results"]["structural_anomalies"][metric],
                )
            for opacity, items in data["synthetic"][seed]["counts"].items():
                paired = recovered["synthetic"][opacity]
                self.assertEqual(len(items), 102)
                self.assertEqual(set(items), {"0/" + key for key in paired})
                for key, row in paired.items():
                    truth = items["0/" + key]["joint"][2]
                    for alternative in row.values():
                        for h, p, t in alternative["counts"].values():
                            self.assertEqual(t, truth)
                            self.assertTrue(0 <= h <= min(p, t))
                if opacity == "0.3":
                    hits = sum(v["joint"][0] > 0 for v in items.values())
                    simpler = sum(
                        v["lower"]["counts"].get("joint", [0])[0] > 0
                        for v in paired.values()
                    )
                    learned = sum(
                        v["learned"]["counts"].get("joint", [0])[0] > 0
                        for v in paired.values()
                    )
                    self.assertGreater(learned, simpler)
                    self.assertGreater(simpler, hits)
