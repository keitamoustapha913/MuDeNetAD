import unittest

import numpy as np
import torch

from peak_discriminator import fit, proposals, training_rows
from peak_discriminator_audit import replay


class PeakTest(unittest.TestCase):
    def test_excludes_query_even_at_edge(self):
        bank = np.zeros((4, 12, 12, 3), "f")
        bank[0, 0, 0] = 1
        clean, changed = next(training_rows(bank, np.random.default_rng(42)))
        np.testing.assert_array_equal(clean[0, 5, 5, :3], 1)
        np.testing.assert_array_equal(clean[..., 3:6], 0)
        np.testing.assert_array_equal(clean[..., 3:9], changed[..., 3:9])
        self.assertFalse(np.array_equal(clean, changed))

    def test_repeatable(self):
        x = np.random.default_rng(42).random((2, 6, 11, 11, 12), dtype="f")
        a, b = [fit(x, 7, steps=2) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_growth_requires_accepted_peak(self):
        field = np.array([[7, 3, 1, 7, 3]], "f")
        actual = proposals(
            field, np.array([0, 0]), np.array([0, 3]), np.array([5, 6]), 5, 2
        )
        np.testing.assert_array_equal(actual, [[False, False, False, True, True]])

    def test_only_empty_integrated_predictions_are_replaced(self):
        lines = [
            "a good/1 0 0 0 0 0",
            "a logical_anomalies/2 4 0 0 1 1",
            "a structural_anomalies/3 4 0 0 0 0",
        ]
        rows = {
            "good/1": {},
            "logical_anomalies/2": {"both": [4, 4, 4]},
            "structural_anomalies/3": {"both": [4, 2, 2]},
        }
        results = replay({"a": {"rows": rows}}, lines)
        self.assertEqual(
            results["both"]["all"]["logical_anomalies"]["correct_pixels"], 1
        )
        self.assertEqual(
            results["both"]["all"]["structural_anomalies"]["correct_pixels"], 2
        )
        with self.assertRaises(ValueError):
            replay({"a": {"rows": rows}}, lines + lines)
