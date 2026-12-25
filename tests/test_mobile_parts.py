import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.mobile_parts import (
    MobileInventory,
    RingSearch,
    envelope,
    radial,
    ranked,
)
from normal_parts.shared_inventory import SharedInventory


class MobileTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_ring_peaks_track_objects_and_keep_an_extra_candidate(self):
        im = np.zeros((100, 192, 3), np.uint8)
        centers = [(18, 70), (115, 25), (95, 40)]
        for p in centers:
            cv.circle(im, p, 6, (180, 180, 180), 2)
        search = RingSearch(6, 2, 1, 0.5, 2)
        found = search.locate(im)
        self.assertEqual(len(found), 3)
        for p in centers:
            self.assertLess(np.linalg.norm(found[:, :2] - p, axis=1).min(), 2)
        self.assertIsNone(search.learn([im] * 6))

    def test_ranking_does_not_invent_points_on_a_short_list(self):
        z = np.arange(100, dtype="f").reshape(10, 10)
        values = ranked(z, 2, 2, (100, 100))
        self.assertTrue(np.isneginf(values[1:, 2]).all())
        np.testing.assert_array_equal(values[0], [95, 95, 99])

    def test_profiles_are_rotation_invariant(self):
        im = np.zeros((90, 90, 3), np.uint8)
        cv.circle(im, (30, 20), 9, (130, 186, 225), 3)
        first = radial(im, np.array([[30.0, 20.0, 5.0]]), 10)
        rotated = radial(np.rot90(im), np.array([[20.0, 59.0, 2.0]]), 10)
        np.testing.assert_allclose(first, rotated, atol=0.02)

    def test_envelope_uses_cloud_and_rejects_background(self):
        scores = np.zeros((80, 140), "f")
        scores[10:60, 10:60] = 1
        scores[15:70, 65:138] = 1
        scores[30, 60:65] = 1
        cloud = np.array([[[20, 30], [50, 40]], [[30, 45], [32, 50]]])
        mask = envelope(scores, cloud, 8)
        self.assertTrue(mask[40, 50])
        self.assertFalse(mask[40, 110])
        self.assertIsNone(envelope(scores * 0, cloud, 8))

    def fixture(self):
        landmark = Mock(count=2)
        landmark.locate.return_value = (None, np.array([4.0, 4.0, -2.0]))
        types = Mock(expected=np.array([2, 2]))
        types.limit = 4.0
        types.identify.return_value = (np.array([0, 1, 1, 1]), 5.0)
        m = MobileInventory(
            landmark,
            RingSearch(5, 3, 1, 1.0, 4),
            Mock(),
            types,
            8.0,
            np.ones((80, 80), bool),
            np.zeros(32768),
            0.0,
            -1.0,
            2.0,
        )
        m.locate = Mock(
            return_value=np.array(
                [[10.0, 10.0, 4.0], [30, 40, 4], [50, 40, 3], [40, 20, 3], [25, 10, -3]]
            )
        )
        return m

    def test_equal_count_shortage_is_independent_of_order(self):
        im = np.zeros((80, 80, 3), np.uint8)
        model = self.fixture()
        for labels in ([0, 1, 1, 1], [1, 1, 1, 0]):
            model.types.identify.return_value = (np.array(labels), 5.0)
            mask, event = model.predict(im)
            self.assertEqual(event, "type_shortage")
            self.assertTrue(mask.all())
            self.assertFalse(model.predict(im, typed=False)[0].any())
        model.types.identify.return_value = (np.array([0, 0, 1, 1]), 5.0)
        self.assertFalse(model.predict(im)[0].any())

    def test_completion_checks_uncertain_spare_and_requires_stability(self):
        image = np.zeros((80, 80, 3), np.uint8)
        m = self.fixture()
        m.locate.return_value[-1, 2] = 0.0
        self.assertEqual(m.predict(image)[1], "none")
        m.midpoint_control = True
        self.assertEqual(m.predict(image)[1], "type_shortage")
        m.midpoint_control = False
        m.completion = Mock(limit=0.6)
        m.completion.conflict.return_value = 0.7
        m.reliable_types = Mock(return_value=True)
        self.assertEqual(m.predict(image)[1], "type_shortage")
        self.assertEqual(m.predict(image, typed=False)[1], "none")
        m.reliable_types.return_value = False
        self.assertEqual(m.predict(image)[1], "none")
        m.reliable_types.return_value = True
        m.completion.conflict.return_value = 0.6
        self.assertEqual(m.predict(image)[1], "none")
        m.completion.conflict.return_value = 0.9
        m.locate.return_value[-1, 2] = 0.6
        self.assertEqual(m.predict(image)[1], "none")

    def test_damage_evidence_can_veto_whole_region_alarm(self):
        im = np.zeros((80, 80, 3), np.uint8)
        model = self.fixture()
        model.checked = True
        model.texture = (0, 30.0)
        model.landmarks.locate.return_value = (None, np.array([4.0, -2.0, -3.0]))
        model.types.identify.return_value = (np.array([0, 0, 1, 1]), 5.0)
        with patch.object(model, "energy", return_value=np.array([40])):
            self.assertFalse(model.predict(im)[0].any())
        with patch.object(model, "energy", return_value=np.array([10])):
            self.assertEqual(model.predict(im)[1], "missing_other")

    def test_fixed_inventory_does_not_fit_mobile_parts(self):
        train = np.zeros((32, 80, 80, 3), np.uint8)
        with (
            patch("normal_parts.shared_inventory.learn_landmarks"),
            patch(
                "normal_parts.shared_inventory.LandmarkInventory.learn",
                return_value=Mock(fixed=True, centers=np.array([[22, 32]]), radius=8),
            ),
            patch(
                "normal_parts.shared_inventory.LandmarkSupport.learn", return_value=None
            ),
            patch.object(MobileInventory, "learn") as learn,
        ):
            model = SharedInventory(train, 42)
            model.calibrate(train)
            self.assertEqual(model.method, "landmarks")
            learn.assert_not_called()
            self.assertFalse(model.predict(train[0], relations=False)[0].any())

    def test_one_unstable_shift_is_tolerated_but_two_are_not(self):
        model = self.fixture()
        im = np.zeros((80, 80, 3), np.uint8)
        kinds = np.array([0, 0, 1, 1])
        predictions = np.tile(kinds, (9, 1))
        model.types.identify.return_value = (predictions, np.full(9, 8.0))
        parts = model.locate(im)[:4]
        predictions[0, 0] = 1
        self.assertTrue(model.reliable_types(im, parts, kinds))
        predictions[1, 0] = 1
        self.assertFalse(model.reliable_types(im, parts, kinds))

    def test_weak_or_outside_peaks_do_not_veto_shortage(self):
        im = np.zeros((80, 80, 3), np.uint8)
        model = self.fixture()
        model.checked = True
        model.region[:8] = False
        model.region[-8:] = False
        complete = model.locate(im)
        shortage = complete.copy()
        shortage[-2, 2] = -2.0
        outside = complete.copy()
        outside[-2, :2] = [2, 2]
        weak = complete.copy()
        weak[-2, 2] = 0.0
        model.locate.side_effect = [shortage, weak, outside, weak]
        self.assertEqual(model.predict(im)[1], "missing")
        model.locate.side_effect = [shortage, complete]
        self.assertEqual(model.predict(im)[1], "none")

    def test_shortage_survives_identity_and_quantity_uncertainty(self):
        model = self.fixture()
        im = np.zeros((80, 80, 3), np.uint8)
        parts = model.locate(im)[:4]
        kinds = np.array([1, 1, 1, 1])
        predictions = np.tile(kinds, (9, 1))
        predictions[:3, 0] = 0
        predictions[5:, 1] = 0
        model.types.identify.return_value = (predictions, np.full(9, 8.0))
        self.assertTrue(model.reliable_types(im, parts, kinds))
        model.shortage_consensus = False
        self.assertFalse(model.reliable_types(im, parts, kinds))

    def test_shortage_still_needs_consistent_type_and_margin(self):
        model = self.fixture()
        im = np.zeros((80, 80, 3), np.uint8)
        parts = model.locate(im)[:4]
        kinds = np.array([1, 1, 1, 1])
        predictions = np.tile(kinds, (9, 1))
        predictions[:2] = [0, 0, 0, 1]
        model.types.identify.return_value = (predictions, np.full(9, 8.0))
        self.assertFalse(model.reliable_types(im, parts, kinds))
        predictions[:2] = [0, 0, 1, 1]
        self.assertFalse(model.reliable_types(im, parts, kinds))
        predictions[:2] = kinds
        model.types.identify.return_value = (predictions, np.full(9, 1.0))
        self.assertFalse(model.reliable_types(im, parts, kinds))
