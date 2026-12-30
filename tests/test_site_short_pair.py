import unittest

import numpy as np

from normal_parts import site_short_pair as review


class ShortPairTests(unittest.TestCase):
    def setUp(self):
        rows = np.zeros((3, 6))
        rows[:, 0] = 30
        self.view = (
            rows,
            np.array([[10, 20], [11, 20], [10, 70]]),
            np.array([[1.0, 0.0]] * 3),
            None,
        )
        self.scores = np.array([5.0, 5.0, 4.0])
        self.expected = np.array([40, 65])

    def check_pair(self, rows, area=0):
        return review.propose(
            self.view, self.scores, rows, self.expected, (100, 100), 6, 10, area
        )

    def test_support_needs_both_ends(self):
        self.view[0][1, 0] = 50
        _, ids = review.support(self.view, self.scores, 6)
        self.assertEqual(len(ids), 1)
        self.assertEqual(review.support(None, [], 6), (0, None))

    def test_second_short_part_extends_both(self):
        single, both = self.check_pair(np.empty((0, 6)))
        self.assertTrue(both[70, 65])
        self.assertTrue(both[20, 65])
        self.assertFalse(single[70, 65])

    def test_partner_evidence_selects_missing_length(self):
        rows = np.zeros((4, 6))
        rows[:, 0] = 40
        single, both = self.check_pair(rows)
        self.assertTrue(single[20, 65])
        self.assertIs(single, both)
        rows[:, 0] = 65
        self.assertFalse(self.check_pair(rows)[1][20, 65])
        self.assertEqual(self.check_pair(rows, area=120), (None, None))

    def test_normal_inventory_suppresses_alert(self):
        rows = np.zeros((6, 6))
        rows[:, 0] = np.repeat(self.expected, 3)
        rows[:, 5] = np.arange(6)
        self.assertEqual(self.check_pair(rows), (None, None))
