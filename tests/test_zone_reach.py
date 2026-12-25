import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.zone_reach import ZoneReach, outline, weakest


class ReachTests(unittest.TestCase):
    def setUp(self):
        contrast = SimpleNamespace(channels=(2, 0, 200.0))
        self.model = SimpleNamespace(
            extension=SimpleNamespace(contrast=contrast), sign=None
        )
        self.image = np.zeros((80, 112, 3), "uint8")
        self.image[39:42, 64:92, 2] = 60
        self.mat = np.eye(2, 3)

    def test_sustained_gap_only(self):
        with (
            patch(
                "normal_parts.zone_reach.crops", return_value=[(self.image, self.mat)]
            ),
            patch("normal_parts.zone_reach.orient", return_value=[6]),
        ):
            detector = ZoneReach.learn(self.model, [self.image])
            self.assertEqual(detector.minimum, 30)
            self.assertEqual(detector.width, 3)
            self.image[:, 75] = 0
            self.assertIsNone(detector.predict(self.image))
            self.image[:, 75:85] = 0
            self.assertEqual(weakest(self.model, self.image)[0], 0)

    def test_unreliable_orientation_and_empty_views(self):
        self.assertIsNone(ZoneReach.learn(None, [self.image]))
        with (
            patch(
                "normal_parts.zone_reach.crops", return_value=[(self.image, self.mat)]
            ),
            patch("normal_parts.zone_reach.orient", return_value=[0.5]),
        ):
            self.assertIsNone(ZoneReach.learn(self.model, [self.image]))
        with patch("normal_parts.zone_reach.crops", return_value=[]):
            self.assertIsNone(weakest(self.model, self.image))

    def test_outline_uses_inverse_transform(self):
        logits = np.full((32, 40), -8.0, "f")
        self.assertIsNone(outline(logits, self.mat, (64, 80), 3))
        logits[15:17, 14:22] = 8
        mask = outline(logits, self.mat, (64, 80), 3)
        self.mat[:, 2] = [-5, 0]
        shifted = outline(logits, self.mat, (64, 80), 3)
        np.testing.assert_array_equal(np.roll(mask, 5, axis=1), shifted)

    def test_isolated_pixel_does_not_make_a_straight_gap_a_bend(self):
        logits = np.full((32, 40), -8.0, "f")
        logits[15:17, 14:30] = 8
        baseline = outline(logits, self.mat, (64, 80), 2)
        logits[3, 3] = 0.1
        np.testing.assert_array_equal(outline(logits, self.mat, (64, 80), 2), baseline)
