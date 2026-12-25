import unittest

import numpy as np
import torch

from normal_parts.ring_color import (
    INTERIOR,
    RADIUS,
    WIDTHS,
    RingPredictor,
    localize,
    observations,
    radial_limits,
    refine,
)


class RingTests(unittest.TestCase):
    def test_patch_hidden_even_at_boundary(self):
        image = np.random.default_rng(42).integers(
            256, size=(128, 128, 3), dtype=np.uint8
        )
        for width in WIDTHS:
            radius = width // 2
            original = observations(image, width)
            for y, x in ((0, 0), (2, 64), (64, 64), (126, 124), (64, 126)):
                changed = image.copy()
                changed[
                    max(0, y - radius) : y + radius + 1,
                    max(0, x - radius) : x + radius + 1,
                ] = 0
                before = original[y // 2, x // 2]
                after = observations(changed, width)[y // 2, x // 2]
                np.testing.assert_array_equal(before[:6], after[:6])
                self.assertFalse(np.array_equal(before[6:], after[6:]))
        with self.assertRaises(ValueError):
            observations(image, 4)

    def test_constant_surface_has_no_edge_artifacts(self):
        for w in WIDTHS:
            field = observations(np.full((128, 128, 3), 127, np.uint8), w)
            self.assertTrue((field[:, :, :6] == 127).all())
            self.assertTrue((field[:, :, 6:] == 0).all())

    def test_triangular_transform_and_rng(self):
        values = np.random.default_rng(7).normal(size=(512, 9)).astype("f")
        state = torch.random.get_rng_state()
        net = RingPredictor.fit(values, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        inputs = torch.tensor(values)
        hidden = inputs.clone()
        hidden[:, 6:] = 100
        before = (inputs - net.mean) @ net.transform
        after = (hidden - net.mean) @ net.transform
        self.assertTrue(torch.equal(before[:, :6], after[:, :6]))
        self.assertFalse(torch.equal(net.score(before), net.score(after)))

    def test_calibration_and_agreement(self):
        fields = np.random.default_rng(7).uniform(1, 3, (2, 6, 64, 64)).astype("f")
        scale, limit, floor = radial_limits(fields)
        self.assertTrue(np.isinf(limit[RADIUS >= 32]).all())
        joint = (fields / scale[:, None, None, None]).min(0)
        for row in joint:
            self.assertIsNone(localize(row, limit, floor))
        test = np.zeros_like(fields[:, 0])
        test[0, 30:33, 30:33] = 10
        self.assertIsNone(localize(test.min(0), limit, floor))
        test[1] = test[0]
        test[:, 32, 62] = 10
        mask = localize(test.min(0), limit, floor)
        self.assertEqual(mask.sum(), 9)
        self.assertFalse(mask[~INTERIOR].any())

    def test_refine_removes_isolated_pixels_and_uniform_regions(self):
        crop = np.full((128, 128, 3), 180, np.uint8)
        mask = np.zeros((64, 64), bool)
        mask[17:27, 23:27] = True
        mask[51, 51] = True
        self.assertFalse(refine(crop, mask).any())
        crop[35:50, 47:52] = 70
        result = refine(crop, mask)
        self.assertTrue(result[40, 50])
        self.assertFalse(result[102, 102])


class RingBenchmarkTests(unittest.TestCase):
    def test_refits_and_isolated_controls(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads(
            (root / "normal_parts_relationship_benchmark_results.json").read_text()
        )
        archive = json.loads((root / "normal_parts_ring_results.json").read_text())
        self.assertEqual(
            archive["options"], {**baseline["options"], "learn_rings": True}
        )
        self.assertEqual(summarize(archive["runs"]), archive["summary"])
        product = "breakfast_box"
        key = "structural_anomalies/052"
        for seed in ("42", "7"):
            record = archive["runs"][product][seed]
            old = baseline["runs"][product][seed]
            controls = archive["controls"][seed]
            self.assertEqual(controls["scales"], record["rings"])
            self.assertEqual(record["counts"].keys(), old["counts"].keys())
            changed = {
                k: v for k, v in record["counts"].items() if v != old["counts"][k]
            }
            self.assertEqual(changed, controls["counts"]["refined"])
            self.assertEqual(set(changed), {key})
            self.assertEqual(
                record["results"]["logical_anomalies"],
                old["results"]["logical_anomalies"],
            )
            before = old["results"]["structural_anomalies"]
            after = record["results"]["structural_anomalies"]
            self.assertEqual(before["zero_overlap"] - after["zero_overlap"], 1)
            self.assertGreater(after["dice"], before["dice"])
            self.assertGreater(
                after["macro_anomaly_dice"], before["macro_anomaly_dice"]
            )
            self.assertTrue(
                any(k.startswith("good/") for k in controls["counts"]["large"])
            )
            self.assertEqual(set(controls["counts"]["both"]), {key})

            def dice(row):
                h, p, t = row
                return 2 * h / (p + t)

            self.assertGreater(
                dice(changed[key]), dice(controls["counts"]["radial"][key])
            )
