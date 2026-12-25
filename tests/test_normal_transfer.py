import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from normal_parts.audit import audit
from normal_parts.inventory import stable_inventory
from normal_parts.materials import compartments, split
from normal_parts.prepare import prepare
from normal_parts.radial import (
    TypeNet,
    damaged_sector,
    outer_contour,
    small_annulus,
    votes,
)
from normal_parts.report import summarize_run
from normal_parts.surface import Surface
from normal_parts.texture import frequencies, narrow_match, worn_surface


class TransferTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_partial_rim_has_a_localized_gap(self):
        image = np.full((130, 180), 50, np.uint8)
        center = (60, 75)
        cv.circle(image, center, 22, 185, -1)
        cv.circle(image, center, 13, 50, -1)
        self.assertFalse(damaged_sector(image, *center, 22).any())
        image[65:85, 60:90] = 50
        gap = damaged_sector(image, *center, 22)
        self.assertTrue(gap[75, 78])
        self.assertFalse(gap[75, 42])
        self.assertFalse(gap[75, 60])

    def test_contour_preserves_aperture(self):
        image = np.full((130, 180), 40, np.uint8)
        center = (64, 61)
        cv.circle(image, center, 40, 170, -1)
        cv.circle(image, center, 17, 40, -1)
        mask = outer_contour(image, center, 40, 17)
        self.assertTrue(mask[61, 90])
        self.assertFalse(mask[61, 64])
        self.assertFalse(mask[61, 120])

    def test_small_ring_excludes_known_centers(self):
        image = np.full((130, 180), 65, np.uint8)
        center = (60, 75)
        cv.circle(image, center, 16, 150, -1)
        cv.circle(image, center, 7, 65, -1)
        area = np.ones_like(image)
        score, peak = small_annulus(image, [], 22, area)
        self.assertGreater(score, 2)
        np.testing.assert_allclose(peak, center, atol=2)
        residual, _ = small_annulus(image, [(1, *center)], 22, area)
        self.assertLess(residual, 1)

    def test_weak_match_needs_a_narrow_ridge(self):
        image = np.full((120, 240), 60, np.uint8)
        line = np.array([0.8, 0, 28, 58, 193, 58])
        image[58:63, 30:180] = 170
        ridge = narrow_match(image, [line], 22)
        self.assertTrue(ridge[60, 110])
        self.assertFalse(ridge[75, 110])
        image[49:72, 30:180] = 170
        self.assertIsNone(narrow_match(image, [line], 22))

    def test_surface_change_requires_local_contrast(self):
        image = np.full((120, 240, 3), 110, np.uint8)
        line = np.array([1.2, 0, 28, 58, 193, 58])
        warm = (165, 210, 230)
        image[48:73, 90:130] = warm
        mask = worn_surface(image, [line], 22, 0.6)
        self.assertTrue(mask[60, 110])
        self.assertFalse(mask[60, 150])
        image[48:73, :] = warm
        self.assertIsNone(worn_surface(image, [line], 22, 0.6))

    def test_type_count_follows_normal_multiplicity(self):
        rng = np.random.default_rng(42)
        for actual in [[1, 1, 1, 2], [1, 1, 2, 3]]:
            values = np.array([rng.permutation(actual) for _ in range(100)])
            features = values[:, :, None] + rng.normal(0, 0.01, (*values.shape, 3))
            labels, counts = stable_inventory(features, 42)
            self.assertEqual(len(counts), len(set(actual)))
            self.assertEqual(
                sorted(counts), sorted(actual.count(i) for i in set(actual))
            )
            self.assertEqual(labels.shape, values.shape)

    def test_periods_follow_repeated_signal(self):
        signals = np.zeros((100, 65))
        signals[:70, 24] = 1
        signals[70:99, 39] = 1
        signals[-1, 51] = 1
        periods = frequencies(signals)
        self.assertIn(24, periods)
        self.assertIn(39, periods)
        self.assertNotIn(51, periods)

    def test_intrusion_is_inside_enclosing_boundary(self):
        surface = Surface.__new__(Surface)
        surface.background = 19
        image = np.zeros((200, 300), np.uint8)
        image[20:180, 30:270] = 100
        self.assertFalse(surface.intrusion(image).any())
        image[76:105, 138:169] = 0
        mask = surface.intrusion(image)
        self.assertTrue(mask[90, 153])
        self.assertFalse(mask[0].any())

    def test_motion_independent_chambers_follow_data(self):
        sample = np.full((100, 160, 3), 200, np.uint8)
        sample[10:90, 10:65] = [0, 0, 180]
        sample[10:90, 90:145] = [0, 100, 200]
        _, regions = compartments([sample] * 10)
        _, turned = compartments([np.rot90(sample)] * 10)
        self.assertEqual(len(regions), 2)
        for a, b in zip(regions, reversed(turned)):
            np.testing.assert_array_equal(np.rot90(a), b)

    def test_uniform_material_is_not_partitioned(self):
        mask = np.ones((40, 60), bool)
        features = np.zeros((40, 60, 8))
        self.assertEqual(len(split(mask, features)), 1)
        features[:, 23:, 3] = 1
        left, right = split(mask, features)
        self.assertTrue(left[:, :23].all())
        self.assertTrue(right[:, 23:].all())
        self.assertFalse((left & right).any())

    def test_gradient_votes_find_moved_parts(self):
        im = np.full((160, 240), 30, np.uint8)
        for center in [(60, 50), (160, 96)]:
            cv.circle(im, center, 22, 190, -1)
            cv.circle(im, center, 14, 30, -1)
        found = votes(im, 22, np.ones_like(im))
        np.testing.assert_allclose(
            sorted(found[:2, 1:].tolist()), [[60, 50], [160, 96]], atol=2
        )
        self.assertGreater(found[1, 0], 2 * found[2, 0])

    def test_count_constrained_network_predicts_imbalanced_inventory(self):
        rng = np.random.default_rng(42)
        labels = np.array([rng.permutation([0, 1, 1]) for _ in range(50)])
        x = np.eye(2, dtype="f")[labels]
        net = TypeNet.learn(x, labels, [1, 2], 42)
        with torch.no_grad():
            pred = net(torch.tensor([[[1.0, 0.0]] * 3])).argmax(-1)
        self.assertEqual(pred.tolist(), [[0, 0, 0]])

    def test_streamed_archive_preserves_binary_mask_and_resized_pixels(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            sample = np.zeros((800, 1280, 3), "uint8")
            sample[50:150, 100:200] = 255
            source = folder / "set.tar.xz"
            with tarfile.open(source, "w:xz") as tar:
                for name in [
                    "category/train/good/000.png",
                    "category/ground_truth/logical_anomalies/001/000.png",
                ]:
                    data = cv.imencode(".png", sample)[1].tobytes()
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            prepare(source, folder)
            for path in folder.rglob("*.png"):
                a = cv.imread(str(path), 0)
                self.assertEqual(a.shape, (400, 640))
                self.assertEqual(np.count_nonzero(a), 2500)
            self.assertEqual(len(list(folder.rglob("*.png"))), 2)

    def test_audit_counts_false_positives_on_good_images_once(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            report = {"results": {}, "per_image": {}}
            for g in ["good", "logical_anomalies", "structural_anomalies"]:
                for d in ["test", "maps"]:
                    folder = root / d / g
                    folder.mkdir(parents=True)
                    cv.imwrite(str(folder / "000.png"), np.array([[160, 159]], "uint8"))
                anomalous = int(g != "good")
                if anomalous:
                    folder = root / "ground_truth" / g / "000"
                    folder.mkdir(parents=True)
                    cv.imwrite(str(folder / "000.png"), np.array([[255, 0]], "uint8"))
                    report["results"][g] = {"dice": 2 / 3}
                report["per_image"][g + "/000"] = {
                    "hits": anomalous,
                    "predicted": 1,
                    "foreground": anomalous,
                }
            report["results"]["combined"] = {"dice": 0.8}
            (root / "report.json").write_text(json.dumps(report))
            self.assertFalse(audit(root, root)["combined"]["passed"])
            report.update(
                seed=42, model="example", train_images=10, validation_images=10
            )
            for group in report["results"].values():
                group["macro_anomaly_dice"] = 1.0
            (root / "report.json").write_text(json.dumps(report))
            summary = summarize_run(root, root)
            self.assertEqual(summary["results"]["combined"]["defective_images"], 2)
            self.assertEqual(summary["results"]["combined"]["zero_overlap"], 0)
            report["results"]["combined"]["macro_anomaly_dice"] = 0.8
            (root / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "mean per-image"):
                summarize_run(root, root)
            (root / "maps/good/000.png").unlink()
            with self.assertRaises(ValueError):
                audit(root, root)
