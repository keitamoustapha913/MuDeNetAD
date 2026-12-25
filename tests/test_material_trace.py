import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.material_trace import MaterialTrace, Scan
from normal_parts.material_trace_check import insert
from normal_parts.shared_inventory import SharedInventory


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((40, 48), bool)
        self.mask[3:-3, 3:-3] = True
        self.gray = np.random.default_rng(42).integers(
            50, 200, (160, 192), dtype=np.uint8
        )
        self.scan = Scan.from_region(self.mask, self.gray.shape)

    def test_empty_and_tiny_region(self):
        m = np.zeros_like(self.mask)
        self.assertIsNone(Scan.from_region(m, self.gray.shape))
        m[3:6, 3:6] = True
        self.assertIsNone(Scan.from_region(m, self.gray.shape))
        self.assertIsNone(MaterialTrace.learn([], [], m, 42))

    def test_flat_patch_cannot_supply_a_mask(self):
        mask = self.scan.trace(
            np.full_like(self.gray, 128), np.array([60.0, 60.0, 45.0])
        )
        self.assertFalse(mask.any())

    def test_oblique_center_and_extent(self):
        for angle in [0, 35, 90, 135]:
            edited, truth = insert(self.gray, self.scan, np.deg2rad(angle), 1)
            rows = self.scan.candidates(edited)
            self.assertTrue(np.isfinite(rows).all())
            mask = self.scan.trace(edited, rows[rows[:, 3].argmax()])
            self.assertGreater((mask & truth).sum() / (mask | truth).sum(), 0.4)

    def test_repeatable_and_calibrated(self):
        rows = self.scan.candidates(self.gray)
        held = self.scan.candidates(self.gray[::-1])
        state = torch.get_rng_state()
        model = MaterialTrace.from_rows(self.scan, rows, held, 42, steps=10)
        torch.testing.assert_close(torch.get_rng_state(), state)
        other = MaterialTrace.from_rows(self.scan, rows, held, 42, steps=10)
        self.assertEqual(model.report(), other.report())
        for gray in (self.gray, self.gray[::-1]):
            self.assertIsNone(model.predict(cv.cvtColor(gray, cv.COLOR_GRAY2BGR)))

    def test_preserves_other_decisions(self):
        detector = SharedInventory.__new__(SharedInventory)
        trace = Mock()
        detector.traces = [trace]
        trace.predict.return_value = self.mask
        for strength, events in [(0, ["existing"]), (1, []), (0, [])]:
            initial = self.mask.astype("f") * strength
            detector.primary = Mock(return_value=(initial, events))
            _, result = detector.predict(self.gray)
            self.assertEqual(
                result, events if events or strength else ["material_trace"]
            )
        trace.predict.assert_called_once()


class TraceArchiveTests(unittest.TestCase):
    def test_isolated_and_combined_decisions(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        previous, current = [
            json.loads((root / f"normal_parts_{name}_results.json").read_text())
            for name in ("displacement", "material_trace")
        ]
        self.assertEqual(
            current["options"], dict(previous["options"], learn_traces=True)
        )
        self.assertEqual(summarize(current["runs"]), current["summary"])
        runs = current["runs"]["breakfast_box"]
        self.assertEqual(set(runs), {"42", "7"})
        key = "structural_anomalies/005"
        for seed, record in runs.items():
            baseline = previous["runs"]["breakfast_box"][seed]
            models = current["controls"][seed]
            self.assertEqual(record["traces"], [m["model"] for m in models])
            self.assertEqual(
                record["counts"],
                {**baseline["counts"], key: models[0]["test"]["neural"][key]},
            )
            self.assertEqual(record["counts"][key], models[0]["test"]["ratio"][key])
            self.assertNotIn(key, models[0]["test"]["contrast"])
            self.assertGreater(record["counts"][key][0], 0)
            self.assertEqual(
                record["results"]["logical_anomalies"],
                baseline["results"]["logical_anomalies"],
            )
            for model in models:
                for method in ("ratio", "neural"):
                    self.assertFalse(
                        any(k.startswith("good/") for k in model["test"][method])
                    )
                for blend in ("0.75", "1.0"):
                    rows = model["synthetic"][blend]
                    self.assertEqual(len(rows), 102)
                    for row in rows.values():
                        self.assertEqual(set(row), {"ratio", "contrast", "neural"})
                        self.assertEqual(len({t for h, p, t in row.values()}), 1)
                        for h, p, t in row.values():
                            self.assertTrue(t > 0 and 0 <= h <= min(p, t))
