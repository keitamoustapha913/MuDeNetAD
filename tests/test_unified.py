import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from localization_metrics import BIN, histograms, summarize
from normal_parts.unified import OPTIONS, Recount, evaluate


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.audit = Recount(self.root)
        self.report = {
            "inventory_method": "test",
            "seed": 7,
            "train_images": 8,
            "validation_images": 8,
            "per_image": {},
        }
        hist = {}
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            hist[group] = []
            for index in range(2):
                path = self.root / "test" / group / f"{index}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                score = np.zeros((8, 8), np.uint8)
                score[0, 0] = BIN - 1
                score[1:3, 1:3] = BIN
                mask = np.zeros_like(score, bool)
                if group != "good":
                    mask[1:3, 1:3] = True
                    if index:
                        mask[:4, :4] = True
                        score[:] = 0
                    gt = self.root / "ground_truth" / group / path.stem
                    gt.mkdir(parents=True)
                    self.assertTrue(
                        cv.imwrite(str(gt / "000.png"), np.uint8(mask) * 255)
                    )
                self.assertTrue(cv.imwrite(str(path), score))
                self.audit(path, score)
                hist[group].append(histograms(score, mask))
                self.report["per_image"][f"{group}/{index}"] = {
                    "hits": int((mask & (score >= BIN)).sum()),
                    "predicted": int((score >= BIN).sum()),
                    "foreground": int(mask.sum()),
                }
            hist[group] = np.stack(hist[group])
        self.report["results"] = summarize(hist)

    def test_counts_include_normal_false_positives_once(self):
        result = self.audit.verify(self.report)
        import json

        json.dumps(result, allow_nan=False)
        row = result["results"]["combined"]
        self.assertEqual(row["zero_overlap"], 2)
        self.assertEqual(row["predicted"], 16)
        self.assertEqual(row["hits"], 8)
        self.assertAlmostEqual(row["dice"], 16 / 56)
        self.assertAlmostEqual(row["macro_anomaly_dice"], 0.5)
        self.assertFalse(row["passed"])
        self.assertEqual(result["test_images"], 6)

    def test_incomplete_or_duplicate_maps_fail(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.audit(self.root / "test/good/0.png", np.zeros((8, 8), np.uint8))
        del self.audit.rows["good/0"]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.audit.verify(self.report)

    def test_wrong_report_fails(self):
        self.report["results"]["combined"]["macro_anomaly_dice"] = 0.9
        with self.assertRaisesRegex(ValueError, "Dice mismatch"):
            self.audit.verify(self.report)
        self.report["per_image"]["good/1"]["predicted"] = 0
        with self.assertRaisesRegex(ValueError, "Pixel mismatch"):
            self.audit.verify(self.report)

    def test_identical_settings_for_anonymous_directories(self):
        with patch("normal_parts.unified.run") as run, patch.object(Recount, "verify"):
            for name in ("alpha", "beta"):
                evaluate(self.root / name, 42)
        first, second = [vars(call.args[0]).copy() for call in run.call_args_list]
        self.assertNotEqual(first.pop("root"), second.pop("root"))
        self.assertEqual(first, second)
        self.assertTrue(all(first[key] == value for key, value in OPTIONS.items()))


class UnifiedArchiveTests(unittest.TestCase):
    def test_recorded_runs_from_individual_counts(self):
        import json

        from normal_parts.audit import GOALS

        path = Path(__file__).resolve().parents[1] / "normal_parts_unified_results.json"
        archive = json.loads(path.read_text())
        self.assertEqual(archive["options"], OPTIONS)
        self.assertEqual(archive["counts_format"], ["hits", "predicted", "foreground"])
        expected = {
            "juice_bottle": 330,
            "breakfast_box": 275,
            "screw_bag": 341,
            "pushpins": 310,
            "splicing_connectors": 312,
        }
        self.assertEqual(set(archive["runs"]), set(expected))
        for name, runs in archive["runs"].items():
            self.assertEqual(set(runs), {"42", "7"})
            self.assertEqual(runs["42"]["counts"].keys(), runs["7"]["counts"].keys())
            for seed, record in runs.items():
                self.assertEqual(record["seed"], int(seed))
                self.assertEqual(record["test_images"], expected[name])
                self.assertEqual(len(record["counts"]), expected[name])
                self.assertEqual(len(bytes.fromhex(record["png_sha256"])), 32)
                for key, (hits, predicted, truth) in record["counts"].items():
                    self.assertLessEqual(0, hits)
                    self.assertLessEqual(hits, min(predicted, truth))
                    self.assertEqual(truth, runs["42"]["counts"][key][2])
                    self.assertEqual(truth == 0, key.startswith("good/"))
                for group, target in GOALS.items():
                    rows = [
                        row
                        for k, row in record["counts"].items()
                        if group == "combined" or k.split("/")[0] in ("good", group)
                    ]
                    metrics = record["results"][group]
                    h, p, t = map(sum, zip(*rows))
                    self.assertEqual(
                        [h, p, t], [metrics[k] for k in archive["counts_format"]]
                    )
                    per_image = [2 * x / (y + z) for x, y, z in rows if z]
                    self.assertEqual(metrics["zero_overlap"], per_image.count(0))
                    self.assertAlmostEqual(
                        metrics["macro_anomaly_dice"], np.mean(per_image)
                    )
                    self.assertAlmostEqual(metrics["dice"], 2 * h / (p + t))
                    self.assertEqual(metrics["passed"], 2 * h / (p + t) > target)
                    self.assertTrue(metrics["passed"], (name, seed, group))
