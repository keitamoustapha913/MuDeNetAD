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
