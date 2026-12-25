import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.conflict_pixels import (
    ConflictPixels,
    fit_pixels,
    posterior,
    supported,
    templates,
)
from normal_parts.unified import evaluate


class ConflictTests(unittest.TestCase):
    def setUp(self):
        image = np.zeros((36, 64, 3), np.uint8)
        image[4:32, 4:60] = 80
        self.image = image
        self.original = np.ones(image.shape[:2], bool)
        self.centers = np.array([[16, 18], [48, 18]])
        patch_shape = (16, 16)
        change = np.zeros(patch_shape, bool)
        change[7:9, 7:9] = True
        self.link = Mock()
        self.link.classify.return_value = [1]
        self.model = ConflictPixels(
            self.centers,
            8,
            np.stack([np.zeros(64), np.full(64, 1000)]),
            {0: self.link},
            None,
            [(np.ones(patch_shape, bool), change)] * 2,
        )

    def test_require_complete_in_frame_observations_and_conflict(self):
        for points in [self.centers[:1], self.centers * 0, self.centers * np.nan]:
            self.assertIsNone(self.model.predict(self.image, points, self.original))
        self.link.classify.return_value = [0]
        self.assertIsNone(self.model.predict(self.image, self.centers, self.original))

    def test_independent_coordinates_for_each_role(self):
        with patch(
            "normal_parts.conflict_pixels.posterior",
            return_value=np.ones(self.image.shape[:2], "f"),
        ):
            mask = self.model.predict(self.image, self.centers[::-1], self.original)
        self.assertFalse(mask[18, 16])
        self.assertTrue(mask[18, 48])
        self.assertTrue(mask[18, 32])
        self.assertFalse(mask[18, 44])

    def test_isolated_regions_are_not_extensions(self):
        changed = np.zeros_like(self.original)
        changed[2:6, 2:6] = True
        changed[15:20, 30:40] = True
        original = np.zeros_like(changed)
        original[0, 0] = True
        self.assertIsNone(supported(changed, original))
        original[16, 31] = True
        kept = supported(changed, original)
        self.assertEqual(kept.sum(), 50)
        self.assertFalse(kept[4, 4])
        self.assertFalse(kept[0, 0])

    def test_appearance_changes_follow_moving_centers(self):
        x = np.stack([self.image] * 4)
        labels = np.array([0, 1, 0, 1])
        poses = []
        for i, im in enumerate(x):
            p = self.centers + [i, 0]
            a, b = p[0]
            im[b - 1 : b + 1, a - 1 : a + 1] = labels[i] * 200
            poses.append(p[::-1] if i % 2 else p)
        masks = templates(x, poses, labels, self.centers, 8)
        self.assertEqual(masks[0][1].sum(), 4)
        self.assertFalse(masks[1][1].any())

    def test_pixel_model_uses_normal_variant_and_isolates_rng(self):
        y = np.arange(12) % 2
        images = np.full((12, 8, 8, 3), 20, np.uint8)
        images[y == 1] = 230
        initial = torch.random.get_rng_state()
        model = fit_pixels(images, y, 42)
        self.assertTrue(torch.equal(initial, torch.random.get_rng_state()))
        self.assertLess(float(posterior(model, images[0], 1).max()), 0.01)
        self.assertGreater(float(posterior(model, images[1], 1).min()), 0.99)

    def test_cli_dependency(self):
        with self.assertRaises(ValueError):
            evaluate(None, 42, conflict_pixels=True)


class IntegrationTests(unittest.TestCase):
    def test_confirmed_conflict_keeps_confidence_and_adds_borderline_support(self):
        from localization_metrics import BIN
        from normal_parts.shared_inventory import SharedInventory

        detector = SharedInventory.__new__(SharedInventory)
        detector.model = Mock(count=2)
        detector.model.locate.return_value = (np.ones((3, 2)), np.ones(3))
        detector.variant = Mock()
        detector.conflict_pixels = Mock()
        detector.conflict_pixels.predict.return_value = np.array(
            [[True, False, True, False]]
        )
        original = np.float32([[0.1, 0.4, 0.9, 1.0]])
        detector.variant.predict.return_value = (original, ["conflict_1"])
        score, events = detector.primary(None)
        self.assertEqual(events, ["view_conflict"])
        self.assertEqual(round(float(score[0, 0]) * 255), BIN)
        np.testing.assert_array_equal(score[0, 1:], original[0, 1:])
        detector.conflict_pixels.predict.return_value = None
        self.assertIs(detector.primary(None)[0], original)
        detector.variant.predict.return_value = (original, ["moved_1"])
        detector.conflict_pixels.reset_mock()
        self.assertIs(detector.primary(None)[0], original)
        detector.conflict_pixels.predict.assert_not_called()

    def test_view_benchmark_shares_options(self):
        from pathlib import Path

        from normal_parts.benchmark import FEATURES, run
        from normal_parts.unified import OPTIONS

        features = {**FEATURES, "predict_views": True, "conflict_pixels": True}
        with (
            patch(
                "normal_parts.benchmark.evaluate",
                side_effect=lambda *a, **kw: {"options": {**OPTIONS, **kw}},
            ) as fit,
            patch("normal_parts.benchmark.summarize", return_value={}),
        ):
            result = run([Path("one"), Path("two")], [42, 7], context_views=True)
        self.assertEqual(result["options"], {**OPTIONS, **features})
        self.assertEqual(fit.call_count, 4)
        for call in fit.call_args_list:
            self.assertEqual(call.kwargs, features)


class RecountTests(unittest.TestCase):
    def test_refits_and_controls(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import FEATURES, summarize
        from normal_parts.unified import OPTIONS

        def load(name):
            path = (
                Path(__file__).resolve().parents[1]
                / f"normal_parts_{name}_results.json"
            )
            return json.loads(path.read_text())

        base = load("benchmark")
        evidence = load("conflict")
        final = load("view_benchmark")
        options = {
            **OPTIONS,
            **FEATURES,
            "predict_views": True,
            "conflict_pixels": True,
        }
        self.assertEqual(final["options"], options)
        self.assertEqual(final["summary"], summarize(final["runs"]))
        self.assertEqual(final["runs"].keys(), base["runs"].keys())
        self.assertEqual(sum(r["test_images"] for r in final["summary"].values()), 1568)
        for product, seeds in final["runs"].items():
            self.assertEqual(set(seeds), {"42", "7"})
            for seed, record in seeds.items():
                previous = base["runs"][product][seed]
                route = evidence["refits"][product][seed]
                self.assertEqual(route["png_sha256"], previous["png_sha256"])
                self.assertEqual(route["view_prediction"], record["view_prediction"])
                self.assertTrue(all(v["passed"] for v in record["results"].values()))
                if product != "juice_bottle":
                    self.assertEqual(record["png_sha256"], previous["png_sha256"])
                    self.assertEqual(record["counts"], previous["counts"])
                    self.assertEqual(record["results"], previous["results"])
                    self.assertFalse(record["conflict_pixels"])
                    continue
                self.assertEqual(len(record["conflict_pixels"]), 1)
                for metric in ("dice", "macro_anomaly_dice", "aupro_30", "pixel_auroc"):
                    self.assertGreater(
                        record["results"]["logical_anomalies"][metric],
                        previous["results"]["logical_anomalies"][metric],
                    )
        for method, runs in evidence["controls"].items():
            replay = {}
            for seed, record in runs.items():
                counts = base["runs"]["juice_bottle"][seed]["counts"].copy()
                self.assertEqual(record["options"], options)
                self.assertEqual(len(record["changes"]), 22)
                for key, (old, new) in record["changes"].items():
                    self.assertEqual(counts[key], old)
                    self.assertEqual(old[2], new[2])
                    self.assertTrue(key.startswith("logical_anomalies/"))
                    if method == "linked":
                        h, p, t = new
                        self.assertGreater(h * (old[1] + t), old[0] * (p + t))
                    counts[key] = new
                replay[seed] = {**record, "counts": counts}
                if method == "linked":
                    current = final["runs"]["juice_bottle"][seed]
                    self.assertEqual(current["counts"], counts)
                    self.assertEqual(current["results"], record["results"])
                    self.assertEqual(current["png_sha256"], record["png_sha256"])
            summarize({"juice_bottle": replay})
