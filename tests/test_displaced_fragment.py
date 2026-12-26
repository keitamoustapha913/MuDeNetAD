import unittest

import numpy as np

from normal_parts.displaced_fragment import displaced
from normal_parts.displaced_results import verify


class DisplacedTests(unittest.TestCase):
    def test_change_supervises_removed_and_moved_pixels(self):
        y, x = np.ogrid[:96, :96]
        im = np.zeros((96, 96, 3), np.uint8)
        im[abs(np.hypot(y - 48, x - 48) - 10) < 2] = 200

        def draw(change):
            return displaced(
                im, np.array([48, 48], dtype="f"), np.random.default_rng(42), change
            )

        clean, empty = draw(False)
        altered, label = draw(True)
        self.assertFalse(empty.any())
        self.assertTrue(
            ((clean[..., 0] > 150) & (altered[..., 0] < 50) & (label > 0.5)).any()
        )
        self.assertTrue(
            ((clean[..., 0] < 50) & (altered[..., 0] > 150) & (label > 0.5)).any()
        )
        np.testing.assert_array_equal(draw(True)[1], label)

    def test_proposals_are_independent_of_prior(self):
        data = {
            "images": {
                "42": {"x": {"a": [[10, 5, 7], [10, 2, 2]]}},
                "7": {"x": {"a": [[10, 5, 7], [10, 0, 0]]}},
            }
        }
        verify(data)
        data["images"]["7"]["x"]["a"][0][1] = 4
        with self.assertRaises(ValueError):
            verify(data)
