import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_registered_parts as parts


class RegisteredPartsTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat([0, 1], 8)
        self.locations = np.tile([[[15, 20, 10, 10, 5]]], (16, 1, 1)).astype("f")
        self.shifts = np.zeros((16, 2), int)

    def bounds(self):
        return parts.bounds(
            self.locations, self.shifts, (200, 150), (50, 50), self.labels
        )

    def test_scale_and_align_before_intersection(self):
        self.locations[8:, 0, 2:4] = [18, 14]
        self.locations[8:, 0, 0] += 5
        self.shifts[8:, 0] = -15
        np.testing.assert_array_equal(self.bounds(), [[30, 60, 30, 40]])
        self.shifts[8:, 0] = 0
        np.testing.assert_array_equal(self.bounds(), [[33, 60, 27, 40]])

    def test_include_motion_within_each_group(self):
        self.locations[::2, 0, 1] += 3
        np.testing.assert_array_equal(self.bounds(), [[30, 60, 30, 52]])

    def test_not_enough_complete_views_of_a_variant(self):
        self.locations[0, 0, 4] = 0
        self.assertIsNone(self.bounds())

    def test_invalid_regions_decline_the_model(self):
        template = np.ones((50, 50))
        template[:20] = 0
        self.assertTrue(parts.usable(np.array([[0, 25, 12, 12]]), template))
        for box in (
            [-1, 25, 10, 12],
            [0, 20, 7, 10],
            [45, 20, 10, 10],
            [0, 0, 15, 12],
            [0, 20, -10, 10],
        ):
            self.assertFalse(parts.usable(np.array([box]), template))

    def test_one_appearance_does_not_trigger_registration(self):
        with patch.object(
            parts.discovery, "appearance_modes", return_value=np.zeros(16, int)
        ):
            self.assertFalse(
                parts.qualifies(np.zeros((16, 2, 2, 3)), self.locations, 42)
            )

    def test_empty_is_a_prediction_and_spread_is_optional(self):
        model = Mock()
        mask = np.zeros((4, 4), bool)
        model.predict.return_value = (mask.astype("f"), [])
        spread = Mock()
        spread.predict.return_value = ~mask
        with patch.object(parts.data, "read", return_value=np.zeros((4, 4, 3))):
            a, b = next(parts.inspect((model, spread), ["view"]))
            self.assertFalse(a.any())
            self.assertTrue(b.all())
            a, b = next(parts.inspect((model, None), ["view"]))
            self.assertIs(a, b)
