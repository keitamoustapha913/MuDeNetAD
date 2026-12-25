import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.free_space import FreeSpace, filled
from normal_parts.shared_inventory import SharedInventory


class FreeSpaceTests(unittest.TestCase):
    def setUp(self):
        region = np.zeros((48, 64), bool)
        region[6:-6, 6:-6] = True
        self.mobile = SimpleNamespace(region=region, radius=7.0)
        self.image = np.zeros((*region.shape, 3), "uint8")

    def test_fill_enclosed_holes_but_preserve_background(self):
        ring = self.mobile.region.copy()
        ring[12:22, 12:22] = False
        np.testing.assert_array_equal(filled(ring, 3), self.mobile.region)

    def test_constant_input_abstains(self):
        self.assertIsNone(FreeSpace.learn([self.image] * 8, self.mobile, 7, steps=1))

    def test_normal_learning_repeats_without_consuming_global_rng(self):
        rng = np.random.default_rng(42)
        train = rng.integers(0, 256, (10, *self.image.shape), dtype=np.uint8)
        original = torch.get_rng_state()
        a = FreeSpace.learn(train, self.mobile, 7, steps=3)
        b = FreeSpace.learn(train, self.mobile, 7, steps=3)
        self.assertTrue(torch.equal(original, torch.get_rng_state()))
        self.assertGreater(a.threshold, 0)
        self.assertEqual(a.width, 3)
        self.assertEqual(
            a.predict(train[0], self.mobile).shape, self.mobile.region.shape
        )
        np.testing.assert_array_equal(a.fields(train[0]), b.fields(train[0]))

    def test_only_boundary_can_move_and_occupied_interiors_are_excluded(self):
        model = FreeSpace(100, 3)
        inside = np.full(self.mobile.region.shape, -1.0)
        occupied = np.zeros_like(inside)
        occupied[21, 21] = 2
        inside[5, 12] = 1
        inside[0, 12] = 1
        with patch.object(model, "fields", return_value=(inside, occupied)):
            result = model.predict(self.image, self.mobile)
        self.assertTrue(result[5, 12])
        self.assertFalse(result[0, 12])
        self.assertFalse(result[6, 12])
        self.assertFalse(result[21, 21])
        self.assertTrue(result[20, 21])

    def test_only_confirmed_shortages_use_the_network(self):
        detector = SharedInventory.__new__(SharedInventory)
        detector.mobile = Mock()
        detector.pair = None
        detector.free_space = Mock()
        detector.free_space.predict.return_value = self.mobile.region
        for event in ("missing", "missing_other", "type_shortage", "extra", "none"):
            detector.mobile.predict.return_value = (
                np.zeros_like(self.mobile.region),
                event,
            )
            scores, events = detector.primary(self.image)
            self.assertEqual(events, [] if event == "none" else [event])
            self.assertEqual(scores.any(), event not in ("extra", "none"))
        self.assertEqual(detector.free_space.predict.call_count, 3)
        detector.surface = Mock()
        detector.surface.predict.return_value = (
            np.zeros_like(self.mobile.region),
            "filled_center",
        )
        detector.mobile.predict.return_value = (self.mobile.region, "missing")
        self.assertEqual(detector.primary(self.image)[1], ["filled_center"])
        self.assertEqual(detector.free_space.predict.call_count, 3)

    def test_direct_mode_can_follow_a_displaced_region(self):
        model = FreeSpace(100, 3)
        inside = np.full(self.mobile.region.shape, -1.0)
        inside[:3, :3] = 1
        occupied = np.zeros_like(inside)
        occupied[0, 0] = 2
        with patch.object(model, "fields", return_value=(inside, occupied)):
            result = model.predict(self.image)
        self.assertEqual(result.sum(), 8)
        self.assertFalse(result[0, 0])
        self.assertTrue(result[0, 1])

    def test_shift_control_preserves_annotation_and_penalizes_false_positives(self):
        from normal_parts.free_space_check import shift, statistics

        mask = self.mobile.region.astype("uint8")
        self.assertEqual(mask.sum(), shift(mask, 4, 0).sum())
        self.assertLess(shift(mask, 24, 0).sum(), mask.sum())
        stats = statistics([[4, 4, 4], [0, 8, 0]])
        self.assertEqual(stats["dice"], 0.5)
        self.assertEqual(stats["mean"], 1.0)

    def test_sobel_norm_matches_integer_reference_across_buffer_offsets(self):
        import cv2 as cv

        from normal_parts.free_space import gradient

        rng = np.random.default_rng(42)
        image = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        dx = cv.Sobel(gray, cv.CV_32F, 1, 0).astype(np.int32)
        dy = cv.Sobel(gray, cv.CV_32F, 0, 1).astype(np.int32)
        expected = np.sqrt(dx * dx + dy * dy).astype("f")
        for offset in range(8):
            buf = np.empty(image.size + offset, dtype=np.uint8)
            view = buf[offset:].reshape(image.shape)
            view[:] = image
            np.testing.assert_array_equal(gradient(view), expected)

    def test_pose_control_restores_coordinates_and_clips_brightness(self):
        from normal_parts.free_space_check import pose_masks

        image = np.zeros((3, 5, 3), np.uint8)
        image[1, 3, 0] = 250
        model = Mock()
        model.predict.side_effect = lambda view: view[:, :, 0]
        views = dict(pose_masks(model, image))
        for angle in ("0", "90", "180", "270"):
            np.testing.assert_array_equal(views[angle], image[:, :, 0])
        self.assertEqual(views["0.8x"][1, 3], 200)
        self.assertEqual(views["1.2x"][1, 3], 255)


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.model = FreeSpace(100, 3)
        self.mask = np.zeros((25, 25), bool)
        self.mask[4:21, 4:21] = True
        self.image = np.zeros((25, 25, 3), np.uint8)
        self.inside = np.ones(self.mask.shape)
        self.occupied = -self.inside.copy()
        self.model.fields = Mock(return_value=(self.inside, self.occupied))

    def test_reach_is_bounded_and_respects_both_fields(self):
        self.occupied[4, 8] = 1
        self.inside[4, 12] = -1
        before = self.mask.copy()
        result = self.model.refine_outline(self.image, self.mask, 1)
        np.testing.assert_array_equal(self.mask, before)
        self.assertTrue(result[4, 8] and result[4, 12])
        self.assertFalse(result[6, 16])
        self.assertTrue(result[7, 16])
        self.assertFalse(result[~self.mask].any())

    def test_edges_protect_interior_and_empty_result_is_rejected(self):
        self.image[self.mask] = 255
        result = self.model.refine_outline(self.image, self.mask, 1)
        np.testing.assert_array_equal(result, self.mask)
        point = np.zeros_like(self.mask)
        point[10, 10] = True
        result = self.model.refine_outline(self.image, point, 1)
        np.testing.assert_array_equal(result, point)

    def test_calibration_excludes_occupied_pixels_and_abstains_without_samples(self):
        self.occupied[self.mask] = 1
        with patch("normal_parts.free_space.gradient", return_value=np.where(self.mask, 80, 5)):
            self.assertEqual(self.model.background_limit([self.image]), 5)
        self.inside.fill(-1)
        self.assertIsNone(self.model.background_limit([self.image]))

    def test_only_selected_proposals_use_refinement(self):
        detector = SharedInventory.__new__(SharedInventory)
        detector.mobile = Mock()
        detector.free_space = Mock()
        detector.outline_limit = 10
        detector.free_space.refine_outline.return_value = self.mask
        for event in ("unexplained_detail", "enlarged_component", "scene_damage"):
            detector.mobile.predict.return_value = (self.mask, event)
            _, events = detector.primary(self.image)
            self.assertEqual(events, [event])
        self.assertEqual(detector.free_space.refine_outline.call_count, 2)
