import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.stripe_color import (
    FILTERS,
    INTERIOR,
    StripeModel,
    StripeSurface,
    observations,
)


class TestStripeColor(unittest.TestCase):
    def test_middle_pixels_cannot_enter_either_flank(self):
        for i, (kernel, _) in enumerate(FILTERS):
            crop = np.zeros((128, 128, 3), np.uint8)
            crop[56:73, 56:73][kernel > 0] = 255
            vector = observations(crop)[i, 32, 32]
            np.testing.assert_allclose(vector[:6], 0, atol=0.0001)
            np.testing.assert_allclose(vector[6:], 255, atol=0.0001)

    def test_opposite_edge_does_not_wrap_into_scored_support(self):
        crop = np.zeros((128, 128, 3), np.uint8)
        crop[:, :2] = 255
        data = observations(crop)
        np.testing.assert_allclose(data[:, 32, 55:57], 0, atol=0.0001)
        with self.assertRaises(ValueError):
            observations(crop[:64])

    @patch("normal_parts.stripe_color.fields")
    def test_peak_and_average_must_agree_at_one_location(self, fields):
        samples = np.ones((3, 2, 64, 64), "f")
        samples[:, :, 32, 32] = 10
        model = StripeModel(None, samples)
        test = fields.return_value = np.zeros_like(samples[0])
        test[:, 32, 32] = 5
        test[:, ~INTERIOR] = 100
        test[0, 32, 39] = 2
        test[1, 32, 40] = 2
        self.assertIsNone(model.detect(None))
        test[1, 32, 39] = 2
        mask = model.detect(None)
        self.assertTrue(mask[32, 39])
        self.assertFalse(mask[~INTERIOR].any())

    def test_no_normal_validation_crops_disables_model(self):
        inv = Mock()
        inv.components.return_value = None
        surface = StripeSurface.learn(inv, [1], [2], 42)
        self.assertEqual(surface.report(), {})
        self.assertIsNone(surface.predict(np.zeros((40, 40, 3), "uint8")))

    def test_refits_match_independent_refinement_on_silent_images(self):
        import json
        from pathlib import Path

        from normal_parts.benchmark import summarize

        root = Path(__file__).resolve().parents[1]
        baseline = json.loads((root / "normal_parts_ring_results.json").read_text())
        archive = json.loads((root / "normal_parts_stripe_results.json").read_text())
        self.assertEqual(
            archive["options"],
            {
                **baseline["options"],
                "learn_stripes": True,
                "rank_frames": True,
                "learn_continuation": True,
            },
        )
        self.assertEqual(summarize(archive["runs"]), archive["summary"])
        product = "breakfast_box"
        key = "structural_anomalies/034"
        for seed in ("42", "7"):
            old = baseline["runs"][product][seed]
            new = archive["runs"][product][seed]
            control = archive["controls"][seed]
            self.assertEqual(new["stripes"], control["samples"])
            self.assertEqual(new["counts"].keys(), old["counts"].keys())
            changed = {k: v for k, v in new["counts"].items() if v != old["counts"][k]}
            counts = control["counts"]
            self.assertEqual(changed, counts["refined"])
            self.assertEqual(set(changed), {key})
            self.assertEqual(set(counts["both"]), {key})
            self.assertEqual(
                new["results"]["logical_anomalies"], old["results"]["logical_anomalies"]
            )
            before = old["results"]["structural_anomalies"]
            after = new["results"]["structural_anomalies"]
            self.assertEqual(after["zero_overlap"], before["zero_overlap"] - 1)
            for metric in ("dice", "macro_anomaly_dice"):
                self.assertGreater(after[metric], before[metric])

            def dice(method, counts=counts):
                h, p, t = counts[method][key]
                return 2 * h / (p + t)

            self.assertGreater(dice("refined"), dice("expanded"))
            self.assertGreater(dice("refined"), 0.75)
