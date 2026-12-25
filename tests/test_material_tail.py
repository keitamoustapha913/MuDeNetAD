import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.material_tail import MaterialTail, excess
from normal_parts.shared_inventory import SharedInventory


class MaterialTailTests(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((24, 24), bool)
        self.region[4:-4, 4:-4] = True
        self.images = np.full((10, 96, 96, 3), 100, np.uint8)
        self.images[..., 1] = np.arange(10)[:, None, None] + 90

    def test_tails_are_separate_and_repetition_increases_evidence(self):
        a = excess(np.array([1, 4, 7, 7]), [2, 6])
        np.testing.assert_array_equal(a.sum(0), [1, 2])
        np.testing.assert_array_equal(a.max(0), [1, 1])

    def test_no_model_for_empty_or_constant_examples(self):
        for batch, region in (
            (self.images[:0], self.region),
            (self.images[:1], self.region),
            (self.images, ~np.ones_like(self.region)),
        ):
            self.assertIsNone(MaterialTail.learn(batch, self.images, region))

    def test_axis_uses_training_only_and_limits_include_validation(self):
        model = MaterialTail.learn(self.images[:8], self.images[8:], self.region)
        np.testing.assert_allclose(model.axis, [0, 1, 0])
        for im in self.images:
            self.assertIsNone(model.predict(im))
        for value in (0, 255):
            im = self.images[0].copy()
            im[32:64, 32:64, 1] = value
            im[:12, :, 1] = value
            prediction = model.predict(im)
            self.assertTrue(prediction[48, 48])
            self.assertFalse(prediction[:16].any())

    def test_only_silent_predictions_can_change(self):
        detector = SharedInventory.__new__(SharedInventory)
        tail = Mock()
        detector.tails = [tail]
        tail.predict.return_value = self.region
        for strength, events in [(0, ["existing"]), (1, []), (0, [])]:
            initial = self.region.astype("f") * strength
            detector.primary = Mock(return_value=(initial, events))
            _, result = detector.predict(self.images[0])
            self.assertEqual(
                result, events if events or strength else ["material_tail"]
            )
        tail.predict.assert_called_once()


class TailArchiveTests(unittest.TestCase):
    def test_controls_match_both_full_refits(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_surface_benchmark_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_material_tail_results.json").read_text()
        )
        self.assertEqual(archive["summary"], summarize(archive["runs"]))
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_tails": True}
        )
        key = "structural_anomalies/028"
        for seed in ("42", "7"):
            original = baseline["runs"]["breakfast_box"][seed]
            updated = archive["runs"]["breakfast_box"][seed]
            controls = archive["controls"][seed]
            self.assertEqual(updated["tails"], controls["separate"]["models"])
            for c in controls.values():
                for alarm in c["alarms"].values():
                    self.assertEqual(alarm["silent"], [key])
                    self.assertFalse(any(k.startswith("good/") for k in alarm["all"]))
            self.assertEqual(original["counts"][key][1], 0)
            self.assertEqual(
                updated["counts"],
                {**original["counts"], **controls["separate"]["counts"]},
            )
            h, n, t = updated["counts"][key]
            a, b, c = controls["pooled"]["counts"][key]
            self.assertGreater(h / (n + t), a / (b + c))
