import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_palette_agreement import Agreement, confirmed_region
from normal_parts.site_palette_agreement_check import review_controls
from normal_parts.site_palette_stability import population
from normal_parts.site_pooled_patch import Envelope


class AgreementTests(unittest.TestCase):
    def setUp(self):
        self.local = np.zeros((24, 32), np.float32)
        self.neural = np.zeros_like(self.local)
        self.neural[2, 2] = 3
        self.local[2, 7] = 2
        self.local[2, 8:13] = 0.4
        self.local[2, 17] = 4

    def test_stability_population_includes_disjoint_masks_from_either_run(self):
        first = {
            "good/0": (0, 0, 1),
            "structural_anomalies/0": (5, 2, 2),
            "structural_anomalies/1": (5, 0, 5),
            "structural_anomalies/2": (5, 4, 5),
        }
        second = dict(first)
        second["structural_anomalies/0"] = (5, 0, 0)
        second["structural_anomalies/1"] = (5, 3, 3)
        self.assertEqual(population({42: first, 7: second}), list(first)[:3])

    def test_image_agreement_can_be_spatially_wrong(self):
        model = Agreement(None, None, 1, 2)
        self.neural[23, 31] = 4
        with patch.object(
            Agreement, "responses", return_value=(self.local, self.neural)
        ):
            region, controls = review_controls(model, None)
        self.assertFalse(region.any())
        self.assertEqual(controls.tolist(), [True, True, True, False])

    def test_spatial_mode_accepts_a_weak_aligned_peak_but_keeps_context_threshold(self):
        model = Agreement(None, None, 1, 4)
        prior = np.zeros_like(self.local, bool)
        with patch.object(
            Agreement, "responses", return_value=(self.local, self.neural)
        ):
            self.assertFalse(model.predict(None, prior).any())
            self.assertEqual(model.predict(None, prior, spatial_only=True).sum(), 6)
            region, controls = review_controls(model, None, spatial_only=True)
            self.assertEqual(controls.tolist(), [True, False, False, True])
            np.testing.assert_array_equal(
                region, model.predict(None, prior, spatial_only=True)
            )
            self.local[:] = 0
            self.assertFalse(model.predict(None, prior, spatial_only=True).any())

    def test_follow_only_connected_support_near_peak(self):
        region = confirmed_region(self.local, 1, self.neural, 2)
        self.assertEqual(region.sum(), 6)
        self.assertTrue(region[2, 12])
        self.assertFalse(region[2, 17])

    def test_neither_source_can_alarm_alone_or_on_a_tie(self):
        self.assertFalse(confirmed_region(self.local, 1, self.neural, 3).any())
        self.assertFalse(confirmed_region(self.local, 2, self.neural, 1).any())
        self.neural[-1, -1] = 4
        self.assertFalse(confirmed_region(self.local, 1, self.neural, 2).any())

    def test_prediction_preserves_existing_mask_and_scales_empty_input(self):
        model = Agreement(None, None, 1, 2)
        prior = np.zeros((48, 64), bool)
        with patch.object(
            Agreement, "responses", return_value=(self.local, self.neural)
        ) as responses:
            result = model.predict(None, prior)
            self.assertEqual(result.sum(), 24)
            self.assertFalse(prior.any())
            self.assertIs(model.predict(None, result), result)
            responses.assert_called_once()

    def test_relative_distance_discounts_unknown_colors(self):
        dark = np.zeros((32, 32, 3), np.uint8)
        red = dark.copy()
        red[:, :, 2] = 140
        image = dark.copy()
        image[14:17, 14:17] = [0, 0, 180]
        glob = Envelope.learn([red, dark], palette=True).inputs(image)
        local = Envelope.learn([red, dark], surround=True).inputs(image)
        delta = Envelope.learn([red, dark], surround=True, relative=True).inputs(image)
        np.testing.assert_allclose(
            delta[:, :, 16], local[:, :, 16] - glob[:, :, 16], atol=1e-6
        )
        self.assertTrue((delta[:, :, 16] >= 0).all())
        with self.assertRaises(ValueError):
            Envelope.learn([red, dark], relative=True)
