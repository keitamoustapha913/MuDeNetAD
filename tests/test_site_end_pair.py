import unittest

import numpy as np

from normal_parts import site_end_pair as review


class EndPairTests(unittest.TestCase):
    def setUp(self):
        self.expected = np.array([40, 70])
        self.rows = np.array(
            [[40, 10, 35, 20, 0, 90], [40, 10, 35, 60, 0, 90]], float
        ).repeat(2, 0)
        self.directions = np.array([[1, 0], [-1, 0]] * 2)
        self.origins = self.rows[:, 2:4] - 20 * self.directions
        x = np.arange(4 * 19 * 57, dtype="f").reshape(4, 19, 57)
        self.view = (self.rows, self.origins, self.directions, x)

    def test_paired_ends_restore_cross_section_orientation(self):
        x = review.ends(self.view)
        np.testing.assert_array_equal(x[0, 0], x[1, 1, ::-1])
        np.testing.assert_array_equal(x[2, 1], x[3, 0, ::-1])

    def test_direction_duplicates_do_not_inflate_evidence(self):
        score, ids = review.duplicate(self.view, np.ones(4), self.expected)
        np.testing.assert_array_equal(ids, [0, 2])
        self.assertAlmostEqual(score, np.logaddexp(1, 0))
        self.rows[2:, 2:4] = self.rows[:2, 2:4]
        self.assertEqual(
            review.duplicate(self.view, np.ones(4), self.expected), (0, None)
        )

    def test_normal_pair_and_unknown_size_are_ignored(self):
        for size in (70, 20):
            self.rows[2:, 0] = size
            self.assertEqual(
                review.duplicate(self.view, np.ones(4), self.expected), (0, None)
            )

    def test_direction_selects_which_end_to_extend(self):
        mask = review.outline(self.view, [0, 2], self.expected, (90, 100), [2, 1, 1, 2])
        self.assertTrue(mask[20, 70])
        self.assertTrue(mask[60, 5])
        self.assertFalse(mask[60, 70])
        self.assertFalse(mask[:, 35].any())

    def test_no_negative_examples_skip_training(self):
        self.assertIsNone(review.learn([self.view], self.expected, 42))
