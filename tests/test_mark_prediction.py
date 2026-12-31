import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import mark_prediction as mp
from normal_parts.mark_prediction_check import Rotated


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.patch = np.zeros((33, 21, 3), "B")
        self.area = np.zeros((50, 80), bool)
        self.area[:, :60] = True
        self.model = mp.RepeatedError((self.area, 2, 0), Mock(), 10, 4)
        self.hits = [((x, 20, 0), self.patch) for x in (10, 30, 59)]

    def test_masked_pixels_never_enter_context(self):
        other = self.patch.copy()
        other[12:21, 6:15] = 255
        context, target = mp.split([self.patch, other])
        torch.testing.assert_close(context[0], context[1])
        self.assertTrue((target[1] == 1).all())
        self.assertTrue((target[0] == 0).all())

    def test_constant_features_are_finite_and_training_is_seeded(self):
        state = torch.get_rng_state()
        scores = []
        for _ in range(2):
            model = mp.fit([self.patch] * 4, 7, steps=3)
            scores.append(model.score([self.patch])["scaled"])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_array_equal(*scores)
        self.assertIsNone(mp.fit([], 42))

    def test_guard_does_not_rescore_an_existing_mask(self):
        with patch.object(self.model, "scan") as scan:
            self.assertIs(self.model.fill(None, self.area), self.area)
            scan.assert_not_called()

    def test_one_outlier_or_tie_does_not_trigger(self):
        prior = np.zeros_like(self.area)
        for scores in ([], [100], [100, 10, 0]):
            with patch.object(self.model, "scan", return_value=(self.hits, scores)):
                self.assertIs(self.model.fill(self.area, prior), prior)

    def test_warning_requires_second_peak_and_clips_to_material(self):
        with patch.object(self.model, "scan", return_value=(self.hits, [11, 4, 12])):
            result = self.model.fill(self.area, np.zeros_like(self.area))
        self.assertTrue(result[20, 10] and result[20, 59])
        self.assertFalse(result[20, 30])
        self.assertFalse(result[~self.area].any())

    def test_validation_uses_second_score_per_image(self):
        with (
            patch.object(mp, "discover", return_value=(self.area, 2, 0)),
            patch.object(mp, "proposals", return_value=self.hits),
            patch.object(mp, "fit", return_value=Mock()),
            patch.object(
                mp.RepeatedError, "scan", side_effect=[([], [99, 2]), ([], [4, 80, 3])]
            ),
        ):
            model = mp.RepeatedError.fit([None], [None, None], 42, align=False)
        self.assertEqual(model.limit, 4)
        self.assertAlmostEqual(model.support, 3.8)

    def test_isolated_support_tracks_patch_direction(self):
        hits = [((20, 20, 0), self.patch), ((60, 20, np.pi / 2), self.patch)]
        mask = mp.footprint(self.area.shape, hits)
        self.assertTrue(mask[20, 35] and mask[35, 60])
        self.assertFalse(mask[35, 20] or mask[20, 75])
        self.assertFalse(mp.footprint(self.area.shape, [], mode="disk").any())

    def test_touching_detections_keep_disks_in_any_order(self):
        hits = self.hits[:2]
        expected = mp.footprint(self.area.shape, hits, mode="disk")
        for order in (hits, hits[::-1]):
            np.testing.assert_array_equal(
                mp.footprint(self.area.shape, order), expected
            )

    def test_below_threshold_neighbor_cannot_shorten_support(self):
        with patch.object(self.model, "scan", return_value=(self.hits, [11, 4, 12])):
            result = self.model.fill(self.area, np.zeros_like(self.area))
        self.assertTrue(result[20, 25])

    def test_rotation_restores_coordinate_frame(self):
        model = Mock()
        model.predict.side_effect = lambda image: image[:, :, 0] > 0
        image = np.zeros((10, 40, 3), "B")
        image[1, 25] = 255
        np.testing.assert_array_equal(Rotated(model).predict(image), image[:, :, 0] > 0)
