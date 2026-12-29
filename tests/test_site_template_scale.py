import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_template_scale as scale


class ScaleTests(unittest.TestCase):
    def setUp(self):
        self.search = Mock(unit=24)
        self.points = np.array([[0.9, 10, 10], [0.8, 20, 20], [0.3, 25, 25]])
        self.peaks = np.array([[0.75, 0.88, 40, 40, 15], [0.4, 0.4, 60, 60, 18]])
        y, x = np.mgrid[:96, :96]
        distance = np.hypot(y - 40, x - 40)
        self.image = np.uint8((distance >= 8) & (distance <= 16)) * 160
        self.search.scan.return_value = self.image, self.points, self.peaks
        self.model = self.search, 0.5, np.array([0.7, 0.6]), 0.8

    def test_trace_beyond_crop_and_leave_center_open(self):
        mask = scale.propose(self.model, self.image, 0)
        self.assertFalse(mask[40, 40])
        self.assertTrue(mask[40, 55])
        self.assertFalse(mask[40, 60])

    def test_checks_must_agree_at_same_scale(self):
        self.peaks[:, 1] = [0.7, 0.95]
        self.assertIsNone(scale.propose(self.model, self.image, 0))

    def test_require_strict_improvement_and_expected_count(self):
        self.peaks[0, 0] = 0.7
        self.assertIsNone(scale.propose(self.model, self.image, 0))
        self.peaks[0, 0] = 0.75
        self.points[-1, 0] = 0.6
        self.assertIsNone(scale.propose(self.model, self.image, 0))
        self.points[1:, 0] = 0.4
        self.assertIsNone(scale.propose(self.model, self.image, 0))

    def test_preserve_previous_warning(self):
        self.assertIsNone(scale.propose(self.model, self.image, 1))
        self.search.scan.assert_not_called()

    def test_missing_support(self):
        self.assertIsNone(scale.fit([], [], group=None))
        with patch.object(scale.template, "template", return_value=None):
            self.assertIsNone(scale.fit([self.image], [self.image], group=None))
