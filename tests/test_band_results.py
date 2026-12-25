"""Recount the full fits and compare independent component experiments."""

import json
import unittest
from pathlib import Path

from normal_parts.benchmark import summarize


def load(name):
    return json.loads(
        (
            Path(__file__).resolve().parents[1] / f"normal_parts_{name}_results.json"
        ).read_text()
    )


class TestBandResults(unittest.TestCase):
    def test_isolated_and_integrated_predictions(self):
        before = load("film")
        data = load("band")
        self.assertEqual(data["summary"], summarize(data["runs"]))
        self.assertEqual(
            data["options"],
            dict(load("composition_benchmark")["options"], learn_bands=True),
        )
        records = data["runs"]["breakfast_box"]
        self.assertEqual(set(records), {"42", "7"})
        for seed, record in records.items():
            for key, value in data["repeat"][seed].items():
                self.assertEqual(value, record[key])
            previous = before["runs"]["breakfast_box"][seed]
            isolated = data["controls"][seed]
            stress = data["stress"][seed]
            self.assertEqual(isolated["models"], stress["models"])
            self.assertEqual(
                record["bands"],
                [{k: isolated["models"][k] for k in ("short", "wide", "all")}],
            )
            self.assertEqual(set(isolated["original"]), set(previous["counts"]))
            proposals = {
                k: v["agreement"]
                for k, v in isolated["original"].items()
                if "agreement" in v
            }
            self.assertEqual(
                set(proposals), {"structural_anomalies/013", "structural_anomalies/036"}
            )
            self.assertEqual(record["counts"], {**previous["counts"], **proposals})
            self.assertEqual(
                record["results"]["logical_anomalies"],
                previous["results"]["logical_anomalies"],
            )
            for key in ("structural_anomalies", "combined"):
                for measure in ("dice", "macro_anomaly_dice"):
                    self.assertGreater(
                        record["results"][key][measure],
                        previous["results"][key][measure],
                    )
            for group in [isolated, stress]:
                for rows in group["synthetic"].values():
                    self.assertEqual(
                        set(rows),
                        {k for k in record["counts"] if k.startswith("good/")},
                    )
                    for values in rows.values():
                        if "agreement" in values:
                            self.assertTrue({"short", "wide", "all"} <= set(values))
                        for h, p, t in values.values():
                            self.assertTrue(0 <= h <= min(p, t))
            for opacity in ("0.1", "0.2", "0.3"):
                prior = before["recovery"][seed]["synthetic"][opacity]
                current = isolated["synthetic"][opacity]
                for key, methods in current.items():
                    truth = before["synthetic"][seed]["counts"][opacity]["0/" + key][
                        "joint"
                    ][2]
                    self.assertTrue(all(v[2] == truth for v in methods.values()))
                if opacity == "0.1":
                    self.assertGreater(
                        sum(v.get("agreement", [0])[0] > 0 for v in current.values()),
                        sum(
                            v["learned"]["counts"].get("joint", [0])[0] > 0
                            for v in prior.values()
                        ),
                    )
