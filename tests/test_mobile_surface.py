import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.mobile_surface import (
    MobileSurface,
    crops,
    diskdata,
    project,
    raw,
    synth,
    train_local,
    train_scene,
)


class MobileSurfaceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.im = np.full((220, 240, 3), 45, "uint8")
        cv.circle(self.im, (80, 90), 22, (210, 210, 210), 8)
        self.points = np.array([[80.0, 90.0, 4.0], [160.0, 130.0, -3.0]])
        self.template = MobileSurface()
        self.template.appearance = Mock()
        empty = np.zeros(self.im.shape[:2], bool)
        self.template.appearance.unexpected_color.return_value = empty
        self.template.appearance.intrusion.return_value = empty
        self.template.mobile = Mock()
        self.template.mobile.region = ~empty
        self.template.mobile.locate.return_value = self.points
        self.template.mobile.landmarks.locate.return_value = (
            self.points[:, :2],
            np.array([4.0, -3.0]),
        )
        self.template.radius = 17
        self.template.flux_limit = 135

    def test_spare_peak_is_excluded_from_training(self):
        data = diskdata([self.im], [self.points])
        self.assertEqual(data.shape, (1, 64, 64, 3))
        self.assertEqual(
            len(crops([cv.resize(self.im, (120, 110))], [self.points], 15)), 1
        )

    def test_copy_mask_bounds_the_edit(self):
        examples = crops([cv.resize(self.im, (120, 110))], [self.points], 15)
        image = self.im[:80, :80]
        for mode in range(8):
            result, target = synth(image, examples, mode, np.random.default_rng(42))
            np.testing.assert_array_equal(result[target == 0], image[target == 0])
            self.assertEqual(target.max() > 0, mode != 0)

    def test_projection_clips_at_edges(self):
        out = project(np.ones((8, 8)), [1, 2], (40, 40))
        self.assertEqual(out.sum(), 30)
        self.assertFalse(out[-1].any())

    def test_primary_landmark_can_explain_bright_candidate(self):
        self.im[75:105, 65:95] = 220
        self.assertIsNone(self.template.filled(self.im, self.points))
        self.im[115:145, 145:175] = 220
        mask, event = self.template.predict(self.im, "missing")
        self.assertEqual(event, "filled_center")
        self.assertIsNone(self.template.predict(self.im, "type_shortage"))
        self.assertTrue(mask[130, 160])
        self.assertFalse(mask[90, 80])
        self.template.mobile.region[130, 160] = False
        self.assertIsNone(self.template.filled(self.im, self.points))

    def test_missing_part_does_not_trigger_surface_net(self):
        self.template.scene_score = Mock(side_effect=AssertionError)
        self.assertIsNone(self.template.predict(self.im, "missing"))
        self.assertIsNone(self.template.predict(self.im, "none", neural=False))

    def test_color_precedes_enclosure(self):
        self.template.appearance.unexpected_color.return_value[100, 90] = True
        self.assertEqual(self.template.predict(self.im, "none")[1], "unusual_color")
        self.template.appearance.intrusion.assert_not_called()

    def test_local_and_scene_training_smoke(self):
        local = train_local([self.im], [self.points], 42, steps=2)
        self.assertEqual(raw(local, self.im, self.points).shape, (2, 32, 32))
        scene, background = train_scene([self.im], [self.points], 17, 42, steps=2)
        self.assertEqual(background.shape, (110, 120))
        self.assertEqual(scene.raw(np.zeros((110, 120, 4), "uint8")).shape, (55, 60))

    def test_local_damage_is_mapped_to_its_own_peak(self):
        model = self.template
        model.mobile.floor = -1
        model.scene_limit = model.local_limit = 1.0
        model.scene_score = Mock(return_value=(np.zeros((4, 4)), np.zeros((4, 4))))
        model.local = Mock()
        with patch(
            "normal_parts.mobile_surface.raw", return_value=np.ones((1, 32, 32), "f")
        ):
            mask, event = model.predict(self.im, "none")
        self.assertEqual(event, "local_damage")
        self.assertTrue(mask[90, 80])
        self.assertFalse(mask[130, 160])
