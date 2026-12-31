import unittest
from unittest.mock import Mock, patch

import numpy as np

from material_boundary_review import BoundaryReview, reviewed_scene
from normal_parts.live_composition import Composition
from normal_parts.live_scene import Scene


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((6, 8, 3), np.uint8)
        self.patch = np.zeros((6, 8), bool)
        self.patch[2, 1:5] = True
        self.band = np.zeros_like(self.patch)
        self.band[1:4, 2:6] = True
        self.review = BoundaryReview(None, 0, Mock(return_value=self.band))
        self.review.color = Mock(return_value=self.patch.copy())

    def test_keep_outlying_patch_pixels(self):
        before = self.patch.copy()
        result = self.review.predict(self.image, self.patch)
        np.testing.assert_array_equal(result, before | self.band)
        np.testing.assert_array_equal(self.patch, before)
        self.assertFalse(self.review.transition.call_args.args[1].any())

    def test_same_area_is_insufficient(self):
        other = np.roll(self.patch, 1, axis=1)
        self.assertIs(self.review.predict(self.image, other), other)
        self.review.transition.assert_not_called()

    def test_no_new_alarms(self):
        empty = np.zeros_like(self.patch)
        self.assertIs(self.review.predict(self.image, empty), empty)
        self.review.color.assert_not_called()

    def test_require_majority_and_larger_band(self):
        self.band[:, 2] = False
        self.assertIs(self.review.predict(self.image, self.patch), self.patch)
        self.band[:] = self.patch
        self.assertIs(self.review.predict(self.image, self.patch), self.patch)

    def test_installed_after_composition_without_modifying_baseline(self):
        inventory = Mock()
        inventory.predict.return_value = np.zeros_like(self.patch)
        scene = Scene(
            inventory,
            lambda im, mask: mask,
            None,
            composition=Composition((lambda im, mask: self.patch.copy(),)),
        )
        with patch.object(BoundaryReview, "fit", return_value=self.review):
            updated = reviewed_scene(scene, [], [], 42)
        np.testing.assert_array_equal(
            updated.predict(self.image), self.patch | self.band
        )
        np.testing.assert_array_equal(scene.predict(self.image), self.patch)
