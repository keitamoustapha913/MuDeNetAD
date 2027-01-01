import unittest

import numpy as np
import torch

from spill_identity import accept, proposal, train
from spill_identity_report import audit


class IdentityTests(unittest.TestCase):
    def test_vote(self):
        a = np.array([[True, True, False]])
        b = np.array([[True, False, True]])
        self.assertIsNone(proposal([a, None]))
        region, core, agreement = proposal([a, a, b, None])
        np.testing.assert_array_equal(region, a)
        self.assertFalse(core.any())
        self.assertEqual(agreement, 0)

    def test_threshold(self):
        def review(n, score):
            return accept(n, 5, (10, 20), 0, score, None, (1, 2), "whole95")

        self.assertFalse(review(0, 3))
        self.assertFalse(review(3, 1))
        self.assertTrue(review(3, 1.1))
        self.assertFalse(review(30, 2))

    def test_repeat(self):
        bank = torch.arange(300).float().reshape(-1, 15)
        first = train(bank, 42, steps=3)[0]
        second = train(bank, 42, steps=3)[0]
        torch.testing.assert_close(first(bank), second(bank))

    def test_saved_comparisons(self):
        results = [r for r in audit() if r[2] == "whole95"]
        self.assertEqual(len(results), 8)
        for _, _, _, keys, _, totals, misses in results:
            self.assertEqual(
                keys, ["structural_anomalies/016", "structural_anomalies/024"]
            )
            self.assertGreater(totals[1], 89.71)
            self.assertEqual(misses, 15)
