import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.stationary import Stationary, fit, register


class StationaryTest(unittest.TestCase):
    def setUp(self):
        self.ref = np.zeros((96, 112), "uint8")
        cv.circle(self.ref, (48, 54), 24, 155, 4)
        cv.line(self.ref, (20, 12), (90, 13), 110, 5)
        self.image = cv.cvtColor(self.ref, cv.COLOR_GRAY2BGR)

    def test_featureless_and_small_views_abstain(self):
        self.assertIsNone(fit(np.zeros((3, 96, 112), "uint8"), 42, 1))
        self.assertIsNone(fit(self.ref[None, :30, :], 42, 1))

    def test_arbitrary_stationary_shape_learns_repeatably(self):
        ims = np.stack([self.ref] * 5)
        a, ref, pts = fit(ims, 42, 2)
        b, _, _ = fit(ims, 42, 2)
        np.testing.assert_array_equal(ref, self.ref)
        self.assertTrue(len(pts))
        self.assertTrue((ref[tuple(pts.T)] > 0).all())
        for key, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[key]))

    def test_reference_tracks_translation(self):
        obs = cv.warpAffine(self.ref, np.float32([[1, 0, 3], [0, 1, -2]]), (112, 96))
        aligned = register(obs, self.ref)
        self.assertLess(
            cv.absdiff(obs, aligned).sum(), cv.absdiff(obs, self.ref).sum() / 3
        )
        with patch(
            "normal_parts.stationary.cv.findTransformECC", side_effect=cv.error()
        ):
            self.assertIs(register(obs, self.ref), self.ref)

    def test_calibration_abstains_when_normal_and_edits_overlap(self):
        fitted = Mock(), self.ref, np.array([[48, 30]])
        with (
            patch("normal_parts.stationary.fit", return_value=fitted),
            patch.object(Stationary, "response", return_value=(0.5, None)),
        ):
            self.assertIsNone(Stationary.learn([self.image], [self.image], 42))

    def test_strict_calibration_and_score_support(self):
        model = Stationary()
        model.ref = self.ref
        model.limit = 2.0
        model.net = Mock(return_value=torch.full((1, 48, 56), 2.0))
        self.assertIsNone(model.predict(self.image))
        v = torch.full((1, 48, 56), -1.0)
        v[:, 10:30, 5:25] = 5.0
        model.net.return_value = v
        result = model.predict(self.image)
        self.assertTrue(result[40, 30])
        self.assertFalse(result[0, 0])

    def test_existing_decisions_and_disabled_relations_have_priority(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        mask = self.ref > 0
        model.stationary = Mock()
        model.stationary.predict.return_value = mask
        model.support.predict.return_value = (mask, 0, 1)
        self.assertEqual(model.predict(self.image)[1], ["extra"])
        self.assertEqual(model.predict(self.image, relations=False)[1], [])
        model.stationary.predict.assert_not_called()
        model.support.predict.return_value = (np.zeros_like(mask), 0, 0)
        score, events = model.predict(self.image)
        self.assertEqual(events, ["missing_structure"])
        np.testing.assert_array_equal(score > 0, mask)

    def test_control_uses_same_alert_limit(self):
        from normal_parts.stationary_check import compare, contrast_energy

        model = Mock()
        model.ref = self.ref
        model.limit = 1.5
        model.predict.return_value = self.ref > 0
        model.response.return_value = 1.5, self.ref > 0
        pair = compare(model, self.image)
        self.assertIsNone(pair["unaligned"])
        self.assertTrue(pair["aligned"].any())
        self.assertEqual(contrast_energy(self.ref, self.ref), 0.0)
        self.assertGreater(contrast_energy(np.zeros_like(self.ref), self.ref), 0.0)

    def test_scene_polarity_preserves_erased_material(self):
        from normal_parts.stationary_shapes import example

        a, m = example(np.random.default_rng(42), erase=True)
        b, n = example(np.random.default_rng(42), reverse=True, erase=True)
        self.assertTrue(m.any())
        np.testing.assert_array_equal(m, n)
        np.testing.assert_array_equal(255 - a, b)
        _, clean = example(np.random.default_rng(42))
        self.assertFalse(clean.any())
