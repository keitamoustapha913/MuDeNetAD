import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_inventory import SharedInventory
from normal_parts.spare_component import SpareComponent, disk
from normal_parts.spare_transplant import paste


class SpareTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((31, 31, 3), np.uint8)
        self.part = disk(self.image.shape, (15, 15), 3)
        self.image[self.part] = 220
        self.model = SpareComponent(1, 3, True, 5)

    def test_strict_spare_and_complete_inventory(self):
        for last, extra, expected in [
            (3, 2, True),
            (2, 1.5, False),
            (3, 1, False),
            (4, 3, False),
            (4, 3.5, False),
        ]:
            peaks = np.array([[4, 4, last], [15, 15, extra]])
            self.assertEqual(self.model.eligible(peaks), expected)

    def test_calibration_takes_larger_limit_and_checks_polarity(self):
        mobile = SimpleNamespace(radius=5, ceiling=3)
        for train, val in [(1, 2), (2, 1), (3, 1)]:
            mobile.locate = Mock(
                side_effect=[
                    np.array([[15, 15, 4], [5, 4, s]], dtype="f") for s in (train, val)
                ]
            )
            model = SpareComponent.learn(mobile, [self.image], [self.image])
            self.assertEqual(
                model, SpareComponent(2, 3, True, 5) if train < 3 else None
            )
        mobile.locate = Mock(return_value=np.float32([[15, 15, 4], [5, 4, 0]]))
        self.assertIsNone(
            SpareComponent.learn(mobile, [self.image], [255 - self.image])
        )

    def test_masks_and_constant_region(self):
        peaks = np.array([[4, 4, 4], [15, 15, 2]])
        for bright, image in [(True, self.image), (False, 255 - self.image)]:
            model = SpareComponent(1, 3, bright, 5)
            np.testing.assert_array_equal(model.predict(image, peaks), self.part)
            self.assertIsNone(model.predict(np.zeros_like(image), peaks))

    def test_preserves_prior_decisions(self):
        detector = SharedInventory.__new__(SharedInventory)
        detector.mobile = Mock()
        detector.spare_component = Mock()
        detector.spare_component.predict.return_value = self.part
        for strength, events in [(0, ["existing"]), (1, []), (0, [])]:
            detector.primary = Mock(
                return_value=(self.part.astype("f") * strength, events)
            )
            score, result = detector.predict(self.image)
            self.assertEqual(
                result, events if events or strength else ["spare_component"]
            )
        np.testing.assert_array_equal(score > 0, self.part)
        detector.patch_deformation = Mock()
        detector.patch_deformation.predict.return_value = ~self.part
        self.assertEqual(detector.predict(self.image)[1], ["patch_deformation"])
        detector.spare_component.predict.assert_called_once()

    def test_paste_keeps_holes_and_does_not_modify_original(self):
        source = self.image[10:21, 10:21]
        mask = self.part[10:21, 10:21].copy()
        mask[5, 5] = False
        blank = np.zeros_like(self.image)
        out, truth = paste(blank, source, mask, (8, 9), 1, 0.5)
        self.assertFalse(blank.any())
        self.assertFalse(truth[9, 8])
        self.assertEqual(truth.sum(), mask.sum())
        np.testing.assert_array_equal(out[:, :, 0], truth * 110)


class SpareArchiveTests(unittest.TestCase):
    def test_isolated_locator_matches_full_runs(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_contrast_benchmark_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_spare_component_results.json").read_text()
        )
        self.assertEqual(archive["summary"], summarize(archive["runs"]))
        self.assertEqual(
            archive["options"], dict(baseline["options"], check_spare=True)
        )
        synthetic = archive["synthetic"]
        self.assertEqual(synthetic["42"]["sha256"], synthetic["7"]["sha256"])
        for seed in ("42", "7"):
            original = baseline["runs"]["screw_bag"][seed]
            updated = archive["runs"]["screw_bag"][seed]
            controls = archive["controls"][seed]
            self.assertEqual(updated["spare_component"], controls["limits"])
            self.assertEqual(len(original["counts"]), controls["images"])
            changes = {}
            for key, case in controls["candidates"].items():
                self.assertEqual(case["silent"], original["counts"][key][1] == 0)
                if key.startswith("good/"):
                    self.assertIsNone(case["mask"])
                if case["mask"] and case["silent"]:
                    changes[key] = case["mask"]
            self.assertEqual(set(changes), {"structural_anomalies/070"})
            self.assertEqual(updated["counts"], {**original["counts"], **changes})
            for group in ("1/1", "1/0.5", "0.75/1", "0.75/0.5"):
                cases = synthetic[seed]["cases"][group]
                self.assertEqual(
                    set(cases), {k for k in original["counts"] if k.startswith("good/")}
                )
                for strong, close, h, p, t in cases.values():
                    self.assertTrue(0 <= h <= min(p, t) and t > 0)
                    self.assertFalse(strong and p)
                if group.startswith("0.75/"):
                    self.assertGreater(
                        sum(h > 0 for _, _, h, _, _ in cases.values()), 90
                    )
