import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_wave import WaveReview


class WaveReviewTests(unittest.TestCase):
    def setUp(self):
        self.im = np.full((24, 32, 3), 75, "B")
        self.empty = np.zeros(self.im.shape[:2], bool)
        self.hit = self.empty.copy()
        self.hit[6:16, 7:21] = True
        self.model = Mock(limit=2.0, brightness=70, max_median=75)
        self.model.response.return_value = (3.0, (12, 10), None)
        self.model.segment.return_value = self.hit
        self.check = WaveReview(self.model)

    def test_fit_tracks_brightest_validation_median(self):
        from normal_parts.mobile_wave import MobileWave

        im = np.full((120, 120, 3), 50, "B")
        with (
            patch("normal_parts.mobile_wave.train"),
            patch.object(MobileWave, "response", return_value=(0, None, None)),
        ):
            model = MobileWave.learn([im], [im, im + 40], (0, 0, 120, 120), 4, 42)
        self.assertEqual(model.brightness, 70)
        self.assertEqual(model.max_median, 90)

    def test_existing_warning_takes_precedence(self):
        for mask in self.check.options(self.im, self.hit):
            np.testing.assert_array_equal(mask, self.hit)
        self.model.response.assert_not_called()

    def test_cutoff_is_strict(self):
        self.model.response.return_value = (2.0, (12, 10), None)
        self.assertFalse(any(m.any() for m in self.check.options(self.im, self.empty)))
        self.model.segment.assert_not_called()

    def test_brightness_control_only_looks_inside_mask(self):
        dim, opened, ranged = self.check.options(self.im, self.empty)
        self.assertFalse(dim.any())
        np.testing.assert_array_equal(opened, self.hit)
        np.testing.assert_array_equal(ranged, self.hit)
        self.im[self.hit] = 76
        self.assertFalse(self.check.options(self.im, self.empty)[-1].any())
        self.im[self.hit] = 55
        for mask in self.check.options(self.im, self.empty):
            np.testing.assert_array_equal(mask, self.hit)

    def test_no_region_or_no_segment(self):
        self.assertIsNone(WaveReview.learn(None, [self.im], [self.im], 42))
        self.model.segment.return_value = None
        self.assertFalse(any(m.any() for m in self.check.options(self.im, self.empty)))

    def test_learn_uses_detected_geometry_and_restores_rng(self):
        area = Mock()
        area.inv.region = self.hit
        area.inv.pop.radius = 9
        before = torch.random.get_rng_state()

        def fit(*args):
            torch.manual_seed(7)
            return self.model

        with patch("normal_parts.site_wave.MobileWave.learn", side_effect=fit) as learn:
            check = WaveReview.learn(area, [self.im], [self.im], 7)
        self.assertIs(check.model, self.model)
        self.assertEqual(learn.call_args.args[2:], ((7, 6, 14, 10), 18, 7))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_inventory_uses_selected_brightness_control_only_after_patch_review(self):
        from normal_parts.site_inventory import Inventory

        inventory = Inventory(Mock(), wave_review=self.check)
        with patch.object(inventory, "_inventory", return_value=self.empty):
            for mode, expected in zip(
                WaveReview.names, [False, True, True], strict=True
            ):
                inventory.wave_mode = mode
                self.assertEqual(inventory.predict(self.im).any(), expected)
            inventory.patch_memory = Mock()
            inventory.patch_memory.predict.return_value = self.hit
            self.model.response.reset_mock()
            self.assertIs(inventory.predict(self.im), self.hit)
            self.model.response.assert_not_called()

    def test_region_fit_skips_missing_training_or_validation_photos(self):
        for train, val in [([], [self.im]), ([self.im], [])]:
            self.assertIsNone(WaveReview.from_region(self.hit, 9, train, val, 42))

    def test_dim_calibration_uses_all_candidates_as_a_floor(self):
        self.model.response.side_effect = [
            (v, (0, 0), None) for v in [0.0, 1.0, 2.0, 3.0]
        ]
        self.check.calibrate_dim([self.im, self.im - 15, self.im, self.im])
        self.assertAlmostEqual(self.check.dim_limit, 2.9)
        self.model.response.side_effect = None
        self.model.response.return_value = (4.0, (0, 0), None)
        self.assertIs(
            self.check.predict(self.im, self.empty, "wave_conditional"), self.hit
        )

    def test_dim_calibration_retains_strongest_dark_candidate(self):
        self.model.response.side_effect = [(v, (0, 0), None) for v in [1.0, 4.0]]
        self.check.calibrate_dim([self.im, self.im - 15])
        self.assertEqual(self.check.dim_limit, 4.0)
        self.assertIs(
            self.check.predict(self.im, self.hit, "wave_conditional"), self.hit
        )
        self.assertEqual(self.model.response.call_count, 2)

    def test_dim_calibration_without_dark_examples_retains_original_limit(self):
        with self.assertRaises(ValueError):
            self.check.predict(self.im, self.empty, "wave_conditional")
        self.check.calibrate_dim([self.im])
        self.assertEqual(self.check.dim_limit, self.model.limit)
        self.model.segment.return_value = None
        self.assertIs(
            self.check.predict(self.im, self.empty, "wave_conditional"), self.empty
        )

    def test_stronger_evidence_required_for_bright_patterns(self):
        self.check.dim_limit = 1.0
        self.assertIs(
            self.check.predict(self.im, self.empty, "wave_conditional"), self.empty
        )
        self.assertIs(
            self.check.predict(self.im - 15, self.empty, "wave_conditional"), self.hit
        )
        self.model.response.return_value = (3.1, (1, 1), None)
        self.assertIs(
            self.check.predict(self.im, self.empty, "wave_conditional"), self.hit
        )
