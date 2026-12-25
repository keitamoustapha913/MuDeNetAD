import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.compact_completion import CompactCompletion, CompactScan, measurements
from normal_parts.compact_completion_results import METHODS, audit, verify


class TestCompactCompletion(unittest.TestCase):
    def test_scales(self):
        maps = np.zeros((2, 48, 48), "f")
        maps[1, 18:23, 18:23] = 1
        scores = measurements(maps)
        self.assertAlmostEqual(scores["fine"][1], 1)
        self.assertLess(scores["broad"][1], 0.25)
        self.assertEqual(scores["fine"][0], 0)

    def test_preserve_prior(self):
        prior = Mock()
        mask = np.eye(9, dtype=bool)
        prior.predict.return_value = mask
        completion = Mock()
        np.testing.assert_array_equal(
            CompactScan(prior, completion).predict(None), mask
        )
        completion.masks.assert_not_called()
        self.assertIsNone(CompactCompletion.learn([], [], None, 42))

    def test_registered_map_and_fallback(self):
        image = np.zeros((100, 100, 3), np.uint8)
        types = Mock()
        types.locate.return_value = np.array([[51.0, 62.0, 4.0], [10.0, 10.0, 1.0]])
        model = CompactCompletion(
            types, None, np.zeros((48, 48), np.uint8), {"broad": 0.9, "fine": 0.9}
        )
        maps = np.zeros((1, 48, 48), "f")
        maps[0, 20:27, 20:27] = 1
        with (
            patch("normal_parts.compact_completion.vote", return_value=maps),
            patch(
                "normal_parts.compact_completion.align",
                return_value=(None, np.zeros((1, 2))),
            ),
        ):
            masks = model.masks(image)
        self.assertFalse(masks["broad"].any())
        self.assertTrue(masks["fine"][62, 51])
        np.testing.assert_array_equal(masks["either"], masks["fine"])

    def test_invalid_prior_change(self):
        row = {key: [8, 2, 4] for key in METHODS}
        row["fine"] = [8, 3, 6]
        prior = {"images": {"a": {"core": row["prior"]}}}
        with self.assertRaisesRegex(ValueError, "Overwrote"):
            audit({"images": {"a": row}, "limits": {"fine": 0.8, "broad": 0.6}}, prior)

    def test_refits(self):
        root = Path(__file__).resolve().parents[1]

        def load(key):
            return json.loads((root / f"normal_parts_{key}_results.json").read_text())

        runs = load("compact_completion")
        reports = verify(runs, load("texture_outline"))["screw_bag"]
        self.assertEqual(reports.keys(), {"42", "7"})
        for seed, report in reports.items():
            self.assertEqual(len(runs["screw_bag"][seed]["images"]), 341)
            for metric in ("dice", "mean"):
                self.assertGreater(
                    report["broad"]["structural_anomalies"][metric],
                    report["prior"]["structural_anomalies"][metric],
                )
