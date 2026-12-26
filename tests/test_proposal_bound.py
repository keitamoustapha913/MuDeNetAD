import unittest
from itertools import product

import numpy as np

from normal_parts.proposal_bound import bounds, optimum


class ProposalBoundTest(unittest.TestCase):
    def test_exact_against_enumeration(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            h = rng.integers(0, 10, (4, 3))
            p = h + rng.integers(0, 20, (4, 3))
            expected = max(
                2 * h[range(4), choice].sum() / (40 + p[range(4), choice].sum())
                for choice in product(range(3), repeat=4)
            )
            self.assertEqual(optimum(40, h, p), expected)

    def test_complement_and_false_alarms(self):
        rows = {
            "good/0": [[4095], [2], [0]],
            "structural_anomalies/0": [[1, 2, 64], [0, 0, 0], [1, 1, 1]],
            "logical_anomalies/0": [[0], [0], [50]],
        }
        scores = list(bounds(rows))
        self.assertEqual(len(scores), 924)
        self.assertEqual(scores[0], (2 / 6, 2 / 4, 4 / 5))
        self.assertEqual(scores[-1], (2 / 6, 2 / 4, 2 / 4))
