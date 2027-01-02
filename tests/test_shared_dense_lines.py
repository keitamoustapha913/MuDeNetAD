import unittest

import numpy as np
import torch

from normal_parts.shared_dense_lines import decisions, encode, recurrence, select
from normal_parts.shared_rails import Strip


def line(span, y=10, sign=1):
    return Strip(span, 4, span, np.array([25.0, float(y)]), np.eye(2) * sign)


class RecurringLineTests(unittest.TestCase):
    def test_reverse_direction_keeps_features(self):
        a, b = encode([line(50), line(50, sign=-1)], (50, 100))
        torch.testing.assert_close(a, b)

    def test_duplicates_in_one_photo_count_once(self):
        rows = [[line(60), line(50)], [], [line(70), line(40, 40)]]
        counts = list(recurrence(rows, 2, 12))
        np.testing.assert_array_equal(counts[-1], [0.5, 0])

    def test_held_photos_only_determine_limit(self):
        rows = [[line(200), line(50)], [line(60)], [line(61)], [line(90)]]
        limit, found = select(rows, [[0.99, 0.1], [0.1], [0.1], [0.1]], 0.75, 2)
        self.assertEqual(limit, 61)
        self.assertEqual(list(found), [1])

    def test_missing_reference_disables_new_warnings(self):
        rows = [[], [line(50)], [line(110)]]
        scores = decisions(rows, (50, 100), 42, 1)
        self.assertEqual(select(rows, scores, 0.75, 2), (np.inf, {}))

    def test_network_separates_common_and_unfamiliar_lines(self):
        rows = [[line(50)] for _ in range(8)] + [[line(50), line(50, 95)]]
        scores = list(decisions(rows, (100, 100), 42, 8))
        self.assertGreater(scores[-1][0], 0.75)
        self.assertLess(scores[-1][1], 0.75)
