import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from bottle_parts import register
from evaluate_bottle import histograms, load_mask, metrics, summarize


class BottleMetricsTests(unittest.TestCase):
    def test_threshold_and_ranking(self):
        score = np.array([[255, 159], [160, 0]], dtype=np.uint8)
        mask = np.array([[True, True], [False, False]])
        result = metrics(histograms(score, mask))
        self.assertAlmostEqual(result["dice"], 0.5)
        self.assertAlmostEqual(result["iou"], 1 / 3)
        self.assertAlmostEqual(result["pixel_auroc"], 0.75)
        self.assertAlmostEqual(result["pixel_ap"], (1 + 2 / 3) / 2)
        self.assertAlmostEqual(result["aupro_30"], 0.5)

    def test_good_false_positives_count_once(self):
        score = np.array([[255, 0]], dtype=np.uint8)
        good = histograms(score, score < 0)
        anomaly = histograms(score, score > 0)
        result = summarize(
            {
                "good": good[None],
                "logical_anomalies": anomaly[None],
                "structural_anomalies": anomaly[None],
            }
        )
        self.assertAlmostEqual(result["logical_anomalies"]["dice"], 2 / 3)
        self.assertAlmostEqual(result["combined"]["dice"], 4 / 5)
        self.assertAlmostEqual(result["combined"]["image_auroc"], 0.5)

    def test_all_ties(self):
        score = np.zeros((2, 2), dtype=np.uint8)
        result = metrics(histograms(score, np.eye(2, dtype=bool)))
        self.assertEqual(result["pixel_auroc"], 0.5)
        self.assertEqual(result["pixel_ap"], 0.5)
        self.assertEqual(result["dice"], 0)

    def test_mask_union_and_overlay_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "ground_truth" / "logical_anomalies" / "000"
            folder.mkdir(parents=True)
            for name, row in [
                ("000", [0, 240, 0]),
                ("001", [245, 0, 0]),
                ("000_overlay", [255] * 3),
            ]:
                Image.fromarray(np.array([row], dtype=np.uint8)).save(
                    folder / f"{name}.png"
                )
            mask = load_mask(root, "logical_anomalies", Path("000.png"), (1, 3))
            np.testing.assert_array_equal(mask, [[True, True, False]])

    def test_registration_is_reversible(self):
        image = np.zeros((640, 320, 3), dtype=np.uint8)
        image[150:590, 90:251] = 100
        aligned, offset = register(image)
        self.assertEqual(offset, 10)
        np.testing.assert_array_equal(np.roll(aligned, offset, axis=1), image)


class SurfaceTests(unittest.TestCase):
    def test_rim_responds_to_foreign_material_but_not_small_glints(self):
        from bottle_surface import fit_neck, surface_evidence

        normal = np.full((255, 140, 3), 40, dtype=np.uint8)
        reference = fit_neck([normal] * 5)
        image = normal.copy()
        image[42:44, 44:46] = 255
        self.assertLess(surface_evidence(image, reference).max(), 0.625)
        image[40:80, 40:80] = 230
        self.assertGreater(surface_evidence(image, reference)[60, 60], 0.625)

    def test_discoloration_stops_at_normal_liquid(self):
        from bottle_surface import layer_mask

        reference = np.full((640, 320, 3), 160, dtype=np.float32)
        image = reference.copy()
        image[156:225] = 40
        visible = np.zeros((640, 320), dtype=bool)
        visible[156:580, 110:210] = True
        found = layer_mask(image, reference, visible, (0.95, 160, 350))
        self.assertTrue(found[180, 160])
        self.assertFalse(found[250, 160])
        self.assertFalse(found[180, 50])

    def test_missing_ink_responds_only_to_removed_print(self):
        from bottle_surface import missing_ink

        target = np.zeros((26, 98), dtype=np.float32)
        target[5:21, 10:20] = 100
        self.assertEqual(missing_ink(target, target).max(), 0)
        self.assertGreater(missing_ink(target * 0, target)[12, 15], 0.625)
