"""Normal center reuse and preservation of empty interiors."""

import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.mobile_scale import MobileScale, boundaries, cluster, proposals
from normal_parts.mobile_surface import MobileSurface


class ScaleTests(unittest.TestCase):
    def setUp(self):
        image = np.full((220, 288, 3), 45, "uint8")
        cv.circle(image, (140, 110), 40, (201, 201, 201), -1)
        cv.circle(image, (140, 110), 22, (45, 45, 45), -1)
        self.image = image
        self.parts = np.empty((0, 3))

    def test_cluster_combines_nearby_positive_detections(self):
        rows = np.float32([[2, 41, 20], [3, 46, 20], [4, 100, 100], [-9, 40, 20]])
        evidence, center = cluster(rows, 10)
        self.assertEqual(evidence, 5)
        np.testing.assert_allclose(center, [44, 20])
        self.assertIsNone(cluster(rows[-1:], 10))

    def test_edges_recover_inner_and_outer_boundaries(self):
        quality, center, inner, outer = boundaries(
            self.image, np.float32([143, 109]), 15
        )
        self.assertGreater(quality, 0.8)
        np.testing.assert_allclose(center, [140, 110], atol=2)
        self.assertLessEqual(abs(inner - 22), 2)
        self.assertLessEqual(abs(outer - 40), 2)

    def test_suppresses_existing_landmarks_at_every_scale(self):
        def peaks(batch):
            scores = torch.zeros_like(batch)
            h, w = scores.shape[1:]
            scores[:, h // 2, w // 2] = 5
            return scores

        self.assertTrue((proposals(peaks, self.image, self.parts)[:, 0] == 5).all())
        known = np.array([[144, 110, 4]])
        self.assertFalse((proposals(peaks, self.image, known)[:, 0] > 0).any())

    def test_hole_and_validation_limit(self):
        model = MobileScale()
        model.radius = 15
        model.network = Mock()
        rows = np.array([[3, 143, 109], [2, 143, 109]])
        with patch("normal_parts.mobile_scale.proposals", return_value=rows):
            score, _ = model.response(self.image, self.parts)
            model.limit = score
            self.assertIsNone(model.refine(self.image, self.parts))
            model.limit = score / 2
            mask = model.refine(self.image, self.parts)
            self.assertTrue(mask[110, 170])
            self.assertFalse(mask[110, 140])
            self.assertFalse(mask[110, 190])

    def test_refinement_does_not_create_new_alarms(self):
        model = MobileSurface()
        model.mobile = Mock()
        model.mobile.locate.return_value = np.zeros((4, 3))
        model.scale = Mock()
        model.damage = Mock()
        for result in [
            None,
            (None, "filled_center"),
            (None, "unusual_color"),
            (None, "local_damage"),
        ]:
            model.damage.return_value = result
            self.assertIs(model.predict(self.image, "none"), result)
        model.scale.refine.assert_not_called()
        model.damage.return_value = (None, "boundary")
        self.assertEqual(model.predict(self.image, "none", neural=False)[1], "boundary")
        self.assertEqual(model.predict(self.image, "none")[1], "enlarged_component")


class ScaleViewTests(unittest.TestCase):
    def test_inverse_transforms_and_strict_majority(self):
        image = np.zeros((31, 47, 3), "uint8")
        image[4:13, 30:42, 0] = 255
        model = MobileScale()
        mobile = Mock()
        mobile.locate.return_value = np.zeros((4, 3))

        for positives in (4, 5, 8):
            calls = iter(range(8))

            def respond(view, parts, calls=calls, positives=positives):
                self.assertEqual(len(parts), 3)
                return view[:, :, 0] > 0 if next(calls) < positives else None

            with patch.object(model, "refine", side_effect=respond):
                mask = model.consensus(image, mobile)
                if positives > 4:
                    np.testing.assert_array_equal(mask, image[:, :, 0] > 0)
                else:
                    self.assertIsNone(mask)

    def test_votes_require_spatial_agreement(self):
        model = MobileScale()
        mobile = Mock()
        mobile.locate.return_value = np.zeros((4, 3))
        image = np.zeros((32, 32, 3), "uint8")
        mask = np.zeros(image.shape[:2], bool)
        mask[:5, :5] = True
        with patch.object(model, "refine", return_value=mask):
            self.assertIsNone(model.consensus(image, mobile))

    def test_only_resolve_ambiguous_alerts(self):
        image = np.zeros((30, 30, 3), "uint8")
        model = MobileSurface()
        model.mobile = Mock()
        model.check_scale_views = True
        model.scale = Mock()
        model.damage = Mock(return_value=None)
        self.assertIsNone(model.predict(image, "none"))
        self.assertIsNone(model.predict(image, "type_shortage", neural=False))
        model.damage.return_value = (None, "unusual_color")
        self.assertEqual(model.predict(image, "type_shortage")[1], "unusual_color")
        model.scale.consensus.assert_not_called()
        for event, result in [
            ("none", (None, "filled_center")),
            ("type_shortage", None),
        ]:
            model.damage.return_value = result
            model.scale.consensus.return_value = None
            self.assertIs(model.predict(image, event), result)
            model.scale.consensus.return_value = np.ones(image.shape[:2], bool)
            self.assertEqual(model.predict(image, event)[1], "enlarged_component")

    def test_boundary_check_is_independent_of_type_shortage(self):
        image = np.zeros((30, 30, 3), "uint8")
        model = MobileSurface()
        model.mobile = Mock()
        model.mobile.locate.return_value = np.zeros((4, 3))
        model.check_scale_views = True
        model.scale = Mock()
        model.damage = Mock(return_value=(np.zeros((30, 30), bool), "boundary"))
        model.scale.refine.return_value = None
        model.scale.consensus.return_value = None
        self.assertEqual(model.predict(image, "none")[1], "boundary")
        model.scale.consensus.return_value = np.ones((30, 30), bool)
        self.assertEqual(model.predict(image, "none")[1], "enlarged_component")
        model.scale.consensus.reset_mock()
        model.scale.refine.return_value = np.ones((30, 30), bool)
        self.assertEqual(model.predict(image, "none")[1], "enlarged_component")
        model.scale.consensus.assert_not_called()
        model.check_scale_views = False
        model.scale.refine.return_value = None
        self.assertEqual(model.predict(image, "none")[1], "boundary")

    def test_only_discard_spare_when_expected_centers_are_confident(self):
        image = np.zeros((30, 30, 3), "uint8")
        model = MobileSurface()
        model.appearance = Mock()
        model.appearance.unexpected_color.return_value = np.zeros((30, 30), bool)
        model.mobile = Mock(ceiling=3.0, floor=-1.0)
        model.filled = Mock(return_value=np.ones((30, 30), bool))
        for enabled, last, spare, expected in [
            (True, 4, -2, 2),
            (True, 2, -2, 3),
            (True, 4, 0, 3),
            (False, 4, -2, 3),
        ]:
            model.check_scale_views = enabled
            model.mobile.locate.return_value = np.array(
                [[5, 5, 5], [20, 20, last], [15, 20, spare]]
            )
            model.damage(image, "none")
            self.assertEqual(len(model.filled.call_args.args[1]), expected)
