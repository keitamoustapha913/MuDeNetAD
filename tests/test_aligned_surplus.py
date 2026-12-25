import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts.aligned_surplus import place, project, select
from normal_parts.mobile_parts import MobileInventory
from normal_parts.patch_break import patches


class AlignedSurplusTests(unittest.TestCase):
    def test_only_unique_restorative_removal_can_explain_a_novel_part(self):
        labels = np.array([0, 0, 1, 1, 1])
        surplus = np.array([False, False, True, True, True])
        for indices in ([], [0], [1, 2]):
            unknown = np.zeros(5, bool)
            unknown[indices] = True
            active, novel = select(labels, [2, 2], unknown)
            self.assertFalse(novel)
            np.testing.assert_array_equal(active, surplus)
        unknown = np.array([False, False, True, False, False])
        active, novel = select(labels, [2, 2], unknown)
        self.assertTrue(novel)
        np.testing.assert_array_equal(active, unknown)

    def test_places_asymmetric_shape_with_translation_and_rotation(self):
        template = np.zeros((48, 48), np.uint8)
        template[8:40, 10:17] = 255
        template[33:40, 10:34] = 255
        tile = np.zeros((64, 64), np.uint8)
        tile[4:52, 13:61] = np.rot90(template)
        offset, rotated = place(tile, template)
        np.testing.assert_array_equal(offset, [5, -4])
        np.testing.assert_array_equal(rotated, np.rot90(template))
        mask = project(tile.shape, rotated, np.array([31.5, 31.5]) + offset)
        self.assertTrue(mask[tile > 0].all())
        self.assertFalse(mask[0].any())
        self.assertFalse(mask[:, -1].any())

    def test_surplus_crop_includes_last_proposal(self):
        image = np.zeros((150, 150, 3), np.uint8)
        cv.rectangle(image, (95, 95), (105, 105), (230, 230, 230), -1)
        points = np.array([[30, 30], [40, 110], [100, 100]])
        self.assertFalse(patches([image], [points]).any())
        all_tiles = patches([image], [points], spare=False)
        self.assertEqual(all_tiles.shape, (1, 3, 64, 64))
        self.assertEqual(all_tiles[0, -1].max(), 230)

    @patch("normal_parts.mobile_parts.radial", side_effect=AssertionError)
    def test_both_type_decisions_work_without_radial_features(self, radial):
        im = np.zeros((80, 80, 3), np.uint8)
        mobile = MobileInventory(
            Mock(),
            Mock(count=2),
            Mock(),
            None,
            10,
            np.ones((80, 80), bool),
            np.zeros(32768),
            0,
            -1,
            2,
        )
        mobile.landmarks.locate.return_value = None, np.array([3, 3, -2])
        peaks = np.array([[22, 22, 4], [55, 55, 3], [40, 40, -2]])
        mobile.locate = Mock(return_value=peaks)
        mobile.aligned_types = True
        mobile.completion = Mock()
        mobile.completion.shortage.return_value = True
        mobile.registered_surplus = Mock()
        mobile.registered_surplus.predict.return_value = (
            np.ones((80, 80), bool),
            "extra",
        )
        self.assertEqual(mobile.predict(im)[1], "type_shortage")
        peaks[-1, 2] = 3
        self.assertEqual(mobile.predict(im)[1], "extra")
        radial.assert_not_called()
