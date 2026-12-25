import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.registered_color import (
    ColorReference,
    RegisteredColor,
    RegisteredView,
    crop,
    fit_scale,
    project,
    regions,
    register,
)


class RegisteredColorTests(unittest.TestCase):
    def test_project_undoes_mirroring_rotation_and_registration(self):
        image = np.zeros((150, 150, 3), np.uint8)
        cv.circle(image, (66, 82), 6, (255, 255, 255), -1)
        size = (48, 64)
        box = np.array([75.0, 75.0, 40.0, 55.0, 27.0])
        for side in (0, 1):
            patch = crop(image, box, side, size)
            mat = np.float32([[1, 0, 2], [0, 1, -3]])
            shifted = cv.warpAffine(
                patch,
                mat,
                patch.shape[1::-1],
                flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
            )
            back = project(shifted[:, :, 0] > 128, mat, box, side, image.shape[:2])
            # A bilinear crop followed by nearest-neighbor projection may
            # change boundary pixels. Both contours must stay within one pixel.
            truth = image[:, :, 0]
            kernel = np.ones((3, 3), "uint8")
            self.assertTrue(back[cv.erode(truth, kernel) > 0].all())
            self.assertFalse(back[cv.dilate(truth, kernel) == 0].any())
            y, x = np.where(back)
            np.testing.assert_allclose([x.mean(), y.mean()], [66, 82], atol=0.25)

    def test_rigid_registration_is_safe_for_blank_views(self):
        patch = np.zeros((44, 40, 3), np.uint8)
        m = np.eye(2, 3, dtype="f")
        old = m.copy()
        aligned, fit = register(patch, patch[:, :, 0], m)
        np.testing.assert_array_equal(aligned, patch)
        np.testing.assert_array_equal(fit, old)
        np.testing.assert_array_equal(m, old)

    def test_covariance_penalizes_unseen_color_more_than_joint_brightness(self):
        x = np.arange(80, 171, 10, dtype=np.uint8)
        views = np.broadcast_to(x[:, None, None, None], (len(x), 32, 32, 3))
        model = ColorReference.fit(views)
        samples = np.full((2, 32, 32, 3), 155, np.uint8)
        samples[1, :, :, 1] = 95
        field = model.errors(samples)
        self.assertTrue(np.all(field[1] > field[0]))
        self.assertTrue(np.isfinite(field).all())

    def test_mass_counts_connected_support_and_ignores_border(self):
        x = np.zeros((40, 40), "f")
        x[0, 0] = 100
        x[10:12, 10:12] = 3
        x[25, 25] = 4
        labels, mass = regions(x, np.ones_like(x))
        self.assertEqual(len(mass), 3)
        self.assertEqual(mass[0], 0)
        self.assertEqual(mass[labels[10, 10]], 16)
        self.assertEqual(mass[labels[25, 25]], 9)

    def test_scale_determinism(self):
        views = np.random.default_rng(42).integers(
            0, 256, (16, 32, 32, 3), dtype=np.uint8
        )
        ref = ColorReference.fit(views)
        data = [(ref, ref.errors(views))]
        state = torch.get_rng_state()
        scales = [ref.scale(fit_scale(data, 7, steps=2)) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(*scales)
        self.assertTrue((scales[0] >= 1).all())

    def test_reference_folds_exclude_the_entire_source_image(self):
        views = np.broadcast_to(
            np.arange(16, dtype=np.uint8)[:, None, None, None], (16, 32, 32, 3)
        )
        folds = np.arange(16) // 2 % 2
        model, aligned = RegisteredView.prepare((20, 20), views, align=False)
        with patch.object(ColorReference, "fit", wraps=ColorReference.fit) as fit:
            model.calibrate(torch.nn.Linear(12, 1), aligned, folds, [views[0]])
        self.assertEqual(fit.call_count, 2)
        for fold, call in enumerate(fit.call_args_list):
            np.testing.assert_array_equal(call.args[0], views[folds != fold])
        self.assertGreaterEqual(model.limit, model.in_sample)

    def test_abstain_without_normal_pairs(self):
        self.assertIsNone(RegisteredColor.learn(None, [], [], 42))
        surface = Mock()
        surface.boxes.return_value = []
        self.assertIsNone(RegisteredColor.learn(surface, [None], [None], 42))

    def test_pooled_alarm_requires_agreement_with_other_normal_sizes(self):
        surface = Mock(vertical=False)
        model = Mock(limit=4.0, in_sample=2.0)
        labels = np.zeros((44, 40), np.int32)
        labels[18:23, 18:23] = 1
        model.evaluate.return_value = (
            labels,
            np.array([0.0, 6.0]),
            np.eye(2, 3, dtype="f"),
        )
        detector = RegisteredColor(
            surface, {(32, 28): model, (40, 28): Mock(limit=8.0, in_sample=5.0)}
        )
        image = np.zeros((100, 100, 3), np.uint8)
        row = ((32, 28), None, [50, 50, 28, 32, 0], 0)
        with patch.object(detector, "samples", return_value=[row]):
            self.assertIsNone(detector.predict(image))
            self.assertEqual(detector.predict(image, pooled=False).sum(), 25)
            self.assertEqual(detector.predict(image, cross_fit=False).sum(), 25)
            surface.vertical = True
            turned = detector.predict(np.rot90(image, -1), pooled=False)
            surface.vertical = False
            np.testing.assert_array_equal(
                turned, np.rot90(detector.predict(image, pooled=False), -1)
            )

    def test_connector_refits_match_independent_controls(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_surface_benchmark_results.json").read_text()
        )
        archive = json.loads(
            (root / "normal_parts_registered_color_results.json").read_text()
        )
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_registered_color": True}
        )
        self.assertEqual(summarize(archive["runs"]), archive["summary"])
        product = "splicing_connectors"
        for seed in ("42", "7"):
            old = baseline["runs"][product][seed]
            new = archive["runs"][product][seed]
            self.assertEqual(old["counts"].keys(), new["counts"].keys())
            changed = {k: v for k, v in new["counts"].items() if v != old["counts"][k]}
            control = archive["controls"][seed]
            self.assertEqual(control["limits"], new["registered_color"])
            self.assertEqual(control["aligned"], changed)
            recovered = {21, 33, 44}
            if seed == "42":
                recovered.add(14)
            self.assertEqual(
                set(changed), {f"structural_anomalies/{j:03}" for j in recovered}
            )
            for k, (h, p, t) in changed.items():
                self.assertEqual(old["counts"][k], [0, 0, t])
                self.assertGreater(2 * h / (p + t), 0.65)
            self.assertEqual(
                old["results"]["logical_anomalies"], new["results"]["logical_anomalies"]
            )
            before = old["results"]["structural_anomalies"]
            after = new["results"]["structural_anomalies"]
            self.assertEqual(
                before["zero_overlap"] - after["zero_overlap"], len(changed)
            )
            self.assertGreater(after["dice"], before["dice"])
            self.assertGreater(
                after["macro_anomaly_dice"], before["macro_anomaly_dice"]
            )
            self.assertEqual(
                {k for k in control["without_folds"] if k.startswith("good/")},
                {"good/032", "good/063"},
            )
            self.assertIn("structural_anomalies/012", control["without_folds"])
