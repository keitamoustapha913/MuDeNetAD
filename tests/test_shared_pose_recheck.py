import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_pose_recheck import Inspector, aligned, options, reconcile


class RecheckTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(80 * 3, dtype="f").reshape(8, 10, 3)
        self.review = Mock(limits=[1, 1])
        self.prior = np.zeros((32, 40), bool)
        self.prior[16:20, 16:24] = True

    def test_intersection_cannot_grow_prior(self):
        checked = np.roll(self.prior, 3, axis=1)
        result = reconcile(self.prior, checked)
        self.assertIs(result["recheck"], checked)
        np.testing.assert_array_equal(result["subset"], self.prior & checked)
        self.assertEqual(result["subset"].sum(), 20)

    def test_disjoint_or_empty_preserves_alarm(self):
        for other in (~self.prior, np.zeros_like(self.prior)):
            self.assertIs(reconcile(self.prior, other)["subset"], self.prior)

    def test_adjusted_registration_and_inverse_roll(self):
        delta = np.array([2, -3])
        moved = np.roll(self.prior, (8, -12), axis=(0, 1))
        self.review.placements.registered.return_value = {"placed": moved}
        out = aligned(self.review, self.x, (4, 2), self.prior, delta)
        data, shift, empty = self.review.placements.registered.call_args.args
        np.testing.assert_array_equal(data, np.roll(self.x, (-2, 3), axis=(0, 1)))
        np.testing.assert_array_equal(shift, [2, 5])
        self.assertFalse(empty.any())
        np.testing.assert_array_equal(out["subset"], moved)

    def test_healthy_range_and_clipping_skip_recheck(self):
        for delta in [np.array([1, -1]), np.array([4, 0])]:
            result = aligned(self.review, self.x, (0, 0), self.prior, delta)
            self.assertIs(result["subset"], self.prior)
        self.review.placements.registered.assert_not_called()

    @patch("normal_parts.shared_pose_recheck.register")
    def test_inactive_empty_unrelated(self, register):
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(self.x), self.prior)
        blank = np.zeros_like(self.prior)
        self.assertIs(options(self.review, self.x, blank)["subset"], blank)
        register.assert_not_called()
        register.return_value = (self.x, (0, 0))
        self.review.placements.registered.return_value = {"placed": blank}
        self.assertIs(options(self.review, self.x, self.prior)["subset"], self.prior)
        self.review.net.assert_not_called()

    def test_blank_first_pass_is_preserved_in_simulation(self):
        blank = np.zeros_like(self.prior)
        result = aligned(self.review, self.x, (0, 0), blank, np.array([3, 3]))
        self.assertIs(result["recheck"], blank)
        self.review.placements.registered.assert_not_called()

    @patch("normal_parts.shared_pose_recheck.options")
    def test_live_wrapper_uses_full_recheck(self, run):
        run.return_value = {"subset": self.prior, "recheck": ~self.prior}
        output = Inspector(Mock(), self.review).predict(self.x)
        np.testing.assert_array_equal(output, ~self.prior)
