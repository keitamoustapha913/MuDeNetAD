import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from normal_parts import shared_portions as parts


class PortionTests(unittest.TestCase):
    def setUp(self):
        self.items = [(13.0, 35, 75), (13.0, 65, 75), (13.0, 95, 75)]
        self.zone = parts.footprint([self.items], (128, 160))
        self.im = np.zeros((128, 160, 3), np.uint8)
        for r, y, x in self.items:
            cv.circle(self.im, (x, y), int(r), (0, 150, 225), -1)
        self.model = parts.Portions(self.zone, self.zone, 3, 2, None, 0.5, 0.95, 13.0)

    def test_isolated_centers_ignore_spots(self):
        self.im[29, 83] = 0
        self.im[52, 82] = (0, 150, 225)
        peaks = parts.peaks(parts.field(self.im), self.zone)
        self.assertEqual(len(peaks), 3)
        self.assertEqual(parts.descriptors(self.im, peaks).shape, (3, 40))

    def test_shifted_centers(self):
        rotated = cv.rotate(self.im, cv.ROTATE_180)
        shifted = parts.peaks(parts.field(rotated), self.zone[::-1, ::-1])
        self.assertEqual(len(shifted), 3)
        for _, y, x in shifted:
            self.assertLessEqual(abs(x - 84), 1)

    def test_vacancy_preserves_occupied_spots(self):
        mask = parts.vacancy(self.zone, self.items[1:], 13.0)
        self.assertTrue(mask[35, 75])
        self.assertFalse(mask[65, 75] or mask[95, 75])
        self.assertFalse(mask[~self.zone].any())

    def test_missing_region_or_unstable_count(self):
        self.assertEqual(parts.Portions.learn(None, [], [], 42), [])
        detector = Mock(masks=[self.zone])
        self.assertEqual(
            parts.Portions.learn(detector, [self.im], [self.im * 0], 42), []
        )

    @patch.object(parts.roles, "probs")
    def test_confirmation_disagreement(self, probs):
        probs.side_effect = [np.eye(2)[[0, 0, 1]], np.eye(2)[[0, 1, 1]]]
        self.assertIsNone(self.model.violation(self.im, self.items, True))
        self.assertIsNone(self.model.violation(self.im, self.items[:2], True))

    @patch.object(parts.roles, "probs")
    def test_excess_and_complete_replacement(self, probs):
        probs.return_value = np.eye(2)[[0, 0, 1]]
        mask = self.model.violation(self.im, self.items, True)
        self.assertTrue(mask[35, 75] and mask[65, 75])
        self.assertFalse(mask[95, 75])
        probs.return_value = np.eye(2)[[1, 1, 1]]
        np.testing.assert_array_equal(
            self.model.violation(self.im, self.items, True), self.zone
        )

    def test_prior_preserved_when_no_branch_qualifies(self):
        base = Mock()
        inspector = parts.Inspector(base, [])
        self.assertIs(inspector.predict(self.im), base.predict.return_value)
