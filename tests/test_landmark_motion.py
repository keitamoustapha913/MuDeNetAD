import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.landmark_motion import learn_variant_detector, motion_box, within_mode
from normal_parts.shared_inventory import SharedInventory


class LandmarkMotionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.images = np.zeros((40, 100, 120, 3), "uint8")
        self.labels = np.arange(40) % 2
        self.points = rng.integers(-6, 7, (40, 2)) + [60, 50]
        pattern = rng.integers(30, 170, (24, 32, 3), dtype="uint8")
        for im, (x, y), k in zip(self.images, self.points, self.labels, strict=True):
            im[y - 12 : y + 12, x - 16 : x + 16] = pattern + 70 * k
        self.baseline = within_mode(self.images, self.labels)

    def test_motion_localizes_texture(self):
        x, y, w, h = motion_box(
            self.images, self.labels, self.points, self.baseline, 12
        )
        self.assertTrue(x <= 60 <= x + w and y <= 50 <= y + h)
        self.assertTrue(30 <= w < 55 and 22 <= h < 48)

    def test_fixed_or_unrelated_centers_do_not_establish_motion(self):
        for points in [np.tile([60, 50], (40, 1)), self.points[::-1]]:
            self.assertIsNone(
                motion_box(self.images, self.labels, points, self.baseline, 12)
            )

    def test_variation_between_modes_is_excluded(self):
        images = np.zeros_like(self.images)
        images[self.labels == 1] = 150
        self.assertFalse(within_mode(images, self.labels).any())

    def test_single_mode_avoids_registration(self):
        with (
            patch(
                "normal_parts.landmark_motion.appearance_modes",
                return_value=np.zeros(40),
            ),
            patch("normal_parts.landmark_motion.register") as register,
        ):
            self.assertIsNone(learn_variant_detector(Mock(fixed=True), self.images, 42))
            register.assert_not_called()

    def test_background_landmarks_rejected(self):
        inventory = Mock(fixed=True, centers=np.array([[60, 50], [30, 25]]))
        with (
            patch(
                "normal_parts.landmark_motion.appearance_modes",
                return_value=self.labels,
            ),
            patch(
                "normal_parts.landmark_motion.register",
                return_value=(self.images, np.zeros((100, 120)), None),
            ),
        ):
            self.assertIsNone(learn_variant_detector(inventory, self.images, 42))
            inventory.model.locate.assert_not_called()

    def test_delegate_keeps_structural_scores_when_relations_disabled(self):
        model = SharedInventory.__new__(SharedInventory)
        model.variant = Mock()
        im = self.images[0]
        self.assertIs(
            model.predict(im, relations=False), model.variant.predict.return_value
        )
        model.variant.predict.assert_called_once_with(im, relations=False)
