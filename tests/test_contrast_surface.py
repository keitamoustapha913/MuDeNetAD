import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.contrast_surface import (
    ContrastNet,
    ContrastSurface,
    corrupt,
    features,
    interior,
)
from normal_parts.rim import CENTERS


class ContrastTests(unittest.TestCase):
    def test_constant_surface(self):
        image = np.full((140, 140, 3), 130, np.uint8)
        f = features(image, [70, 70, 50])
        self.assertEqual(f.shape, (729, 6, 9))
        np.testing.assert_array_equal(f[..., :3], 130)
        np.testing.assert_array_equal(f[..., 3:], 0)

    def test_only_center_difference_changes(self):
        a = torch.ones(100, 9)
        for mode in ("scale", "noise"):
            b = corrupt(a, mode)
            torch.testing.assert_close(b[:, :6], a[:, :6])
            self.assertFalse(torch.equal(a[:, 6:], b[:, 6:]))
            if mode == "scale":
                self.assertTrue(((b[:, 6:] >= 1) & (b[:, 6:] <= 5)).all())
                torch.testing.assert_close(b[:, 6], b[:, 8])
        torch.testing.assert_close(a, torch.ones_like(a))

    def test_fit_is_repeatable_and_keeps_rng(self):
        f = np.random.default_rng(42).standard_normal((300, 9)).astype("f")
        state = torch.get_rng_state()
        a = ContrastNet.fit(f, 42, "scale", steps=4)
        torch.testing.assert_close(state, torch.get_rng_state())
        b = ContrastNet.fit(f, 42, "scale", steps=4)
        np.testing.assert_array_equal(a.score(f), b.score(f))

    def test_joint_location_scale_and_support(self):
        row = np.array([80, 80, 50])
        inventory = SimpleNamespace(components=lambda image: ([row], [1]))
        models = [Mock(), Mock()]
        fields = np.zeros((2, len(CENTERS), 6))
        for model, field in zip(models, fields, strict=True):
            model.score.return_value = field
        obj = ContrastSurface(inventory, models, {1: np.ones((2, 6))})
        center = np.argmin(np.linalg.norm(CENTERS, axis=1))
        self.assertTrue(interior(row)[center])
        self.assertFalse(interior(row)[0])
        fields[:, 0, 1] = 5
        fields[0, center, 1] = 3
        fields[1, center, 2] = 3
        image = np.zeros((160, 160, 3), np.uint8)
        self.assertIsNone(obj.predict(image))
        fields[1, center, 1] = 1
        self.assertIsNone(obj.predict(image))
        fields[1, center, 1] = 2
        self.assertTrue(obj.predict(image)[80, 80])

    def test_validation_is_not_used_for_training(self):
        inventory = SimpleNamespace(components=lambda image: ([[80, 80, 50]], [1]))
        train = np.full((1, 160, 160, 3), 90, np.uint8)
        validation = train + 20

        def fake_score(x):
            return x[..., 0]

        with patch.object(
            ContrastNet, "fit", return_value=SimpleNamespace(score=fake_score)
        ) as fit:
            obj = ContrastSurface.learn(inventory, train, validation, 42)
            for call in fit.call_args_list:
                np.testing.assert_array_equal(call.args[0][:, 0], 90)
            np.testing.assert_array_equal(obj.limits[1], 110)

    def test_existing_decisions_precede_contrast(self):
        from normal_parts.shared_inventory import SharedInventory

        detector = SharedInventory.__new__(SharedInventory)
        model = Mock()
        detector.contrast_surface = [model]
        area = np.eye(10, dtype=bool)
        model.predict.return_value = area
        for strength, events in [(0, ["existing"]), (1, []), (0, [])]:
            detector.primary = Mock(return_value=(area.astype("f") * strength, events))
            scores, result = detector.predict(np.zeros((10, 10, 3), np.uint8))
            self.assertEqual(
                result, events if events or strength else ["surface_contrast"]
            )
        model.predict.assert_called_once()
        np.testing.assert_array_equal(scores > 0, area)

    def test_context_ablation_keeps_only_differences(self):
        from normal_parts.contrast_controls import NoContext

        values = np.random.default_rng(42).standard_normal((300, 9)).astype("f")
        predictor = Mock()
        with patch.object(ContrastNet, "fit", return_value=predictor) as fit:
            models = NoContext.fit_models(values, 7)
        self.assertEqual(len(models), 2)
        for call in fit.call_args_list:
            np.testing.assert_array_equal(call.args[0], values[:, -3:])
        models[0].score(values)
        np.testing.assert_array_equal(predictor.score.call_args.args[0], values[:, -3:])


class ContrastArchiveTests(unittest.TestCase):
    def test_isolated_controls_match_full_refits(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads((root / "normal_parts_rim_results.json").read_text())
        archive = json.loads(
            (root / "normal_parts_contrast_surface_results.json").read_text()
        )
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_contrast_surface": True}
        )
        self.assertEqual(archive["summary"], summarize(archive["runs"]))
        keys = {f"structural_anomalies/{n}" for n in ("054", "055", "060")}
        for seed in ("42", "7"):
            original = baseline["runs"]["breakfast_box"][seed]
            updated = archive["runs"]["breakfast_box"][seed]
            controls = archive["controls"][seed]
            self.assertEqual(updated["contrast_surface"], controls["limits"])
            methods = controls["counts"]
            self.assertEqual(set(methods["interior"]), keys)
            self.assertEqual(methods["both"], methods["interior"])
            self.assertEqual(
                updated["counts"], {**original["counts"], **methods["interior"]}
            )
            for key in keys:
                self.assertEqual(original["counts"][key][1], 0)
                h, p, t = methods["interior"][key]
                a, b, c = methods["refined"][key]
                self.assertGreater(h / (p + t), a / (b + c))
                self.assertGreater(2 * h / (p + t), 0.5)
            for control in archive["ablations"][seed].values():
                self.assertFalse(keys.intersection(control))
        repeat = archive["repeat"]
        self.assertEqual(repeat["images"], 275)
        self.assertEqual(repeat["discovery_seed"], 42)
        self.assertEqual(set(repeat["active"]), {"42", "7", "19", "123", "2026"})
        base = baseline["runs"]["breakfast_box"]["42"]["counts"]
        for rows in repeat["active"].values():
            for key, (h, p, t) in rows.items():
                self.assertEqual(t, base[key][2])
                self.assertTrue(0 <= h <= min(p, t))
        self.assertEqual(
            {k: v for k, v in repeat["active"]["42"].items() if not base[k][1]},
            archive["controls"]["42"]["counts"]["interior"],
        )
