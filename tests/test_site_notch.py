import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_notch import Notch, candidates, contrast


class NotchTests(unittest.TestCase):
    def test_wrap_and_rotation(self):
        z = np.zeros((2, 128, 18))
        z[0, :7, 0] = 4
        z[0, :7, 1] = 3
        z[1] = 7
        scores = contrast(z)
        np.testing.assert_array_equal(scores[0], np.full(5, 5))
        np.testing.assert_array_equal(scores[1], np.zeros(5))
        np.testing.assert_array_equal(scores, contrast(np.roll(z, -3, axis=1)))

    def test_votes_must_support_same_part(self):
        scores = np.array([[2, 2, 1, 1, 1], [1, 1, 2, 2, 1], [2, 1, 2, 1, 2]])
        flags = candidates(scores, np.ones(5))
        np.testing.assert_array_equal(flags["vote"], [False, False, True])

    def test_refine_preserves_existing_and_uses_matching_seed(self):
        detector = Notch(None, {}, np.ones(5))
        old = np.eye(2, dtype=bool)
        new = ~old
        detector.options = Mock(
            return_value=[("7", "5", old), ("42", "vote", old), ("7", "vote", new)]
        )
        self.assertIs(detector.refine(None, old, 7), old)
        detector.options.assert_not_called()
        self.assertIs(detector.refine(None, old & False, 7), new)
