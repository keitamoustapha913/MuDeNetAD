from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import interior_depth as depth
from normal_parts.interior_depth_check import challenge
from normal_parts.interior_scales import cascade


class DepthTests(TestCase):
    def test_paired_edits_retain_original(self):
        image = np.zeros((90, 90, 3), "B")
        image[:, :, 1] = 180
        a = depth.fade(image, np.random.default_rng(42))
        b = depth.fade(image, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        self.assertTrue((a[:, :, 0] > 0).any())
        self.assertFalse(image[:, :, 0].any())
        self.assertEqual(depth.context_inputs(image).shape, (30, 30, 32))

    def test_no_geometry_in_student_prediction(self):
        image = np.zeros((30, 30, 3), "B")
        mask = np.ones((30, 30), bool)
        with patch.object(
            depth, "learn", return_value=lambda im: np.full((10, 10), 2.0)
        ):
            gate = depth.fit([image], [image], mask, 8)
        with patch.object(depth.flow, "depth", side_effect=AssertionError):
            self.assertFalse(gate(image).any())

    def test_fallback_only_for_empty(self):
        blank = np.zeros((4, 4), bool)
        mask = np.eye(4, dtype=bool)
        first = Mock(return_value=mask)
        second = Mock(return_value=mask)
        check = cascade([first, second])
        self.assertIs(check(None, mask), mask)
        first.assert_not_called()
        self.assertIs(check(None, blank), mask)
        second.assert_not_called()
        first.return_value = blank
        self.assertIs(check(None, blank), mask)
        second.assert_called_once_with(None, blank)

    def test_no_edit_outside_eligible_crop(self):
        image = np.zeros((120, 120, 3), "B")
        image[:, :, 2] = 255
        crop = np.s_[30:90, 30:90]
        allowed = np.zeros((20, 20), bool)
        rng = np.random.default_rng(2)
        self.assertIsNone(challenge(image, crop, allowed, rng))
        allowed[0, 0] = True
        view, changed = challenge(image, crop, allowed, rng)
        self.assertTrue(changed[30, 30])
        self.assertEqual(changed.sum(), changed[crop].sum())
        np.testing.assert_array_equal(changed, (view != image).any(2))
