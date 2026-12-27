import unittest

import numpy as np

from normal_parts.site_match import alarms, distances, evidence
from normal_parts.site_match_results import decisions


class MatchTest(unittest.TestCase):
    def test_synthetic_target_does_not_change_context(self):
        rng = np.random.default_rng(42)
        bank = rng.normal(size=(25, 8, 8, 3))
        q = rng.normal(size=(6, 8, 8, 3))
        d, idx, w = distances(bank, q)
        normal = evidence(d, idx, w)
        perm = np.roll(np.arange(len(q)), 1)
        fake = evidence(d, idx, w, perm)
        np.testing.assert_array_equal(fake[:, :, :3], normal[perm, :, :3])
        np.testing.assert_array_equal(fake[:, :, [6, 10]], normal[:, :, [6, 10]])
        self.assertTrue(np.all(fake[:, :, [5, 9]] >= 0))
        self.assertGreater(abs(fake[:, :, 7] - normal[:, :, 7]).max(), 0)

    def test_context_disjoint(self):
        rng = np.random.default_rng(7)
        bank = rng.normal(size=(30, 8, 8, 3))
        q = bank[:2].copy()
        d, idx, w = distances(bank, q)
        self.assertFalse(np.isin(idx[0], [0, 1, 2, 8, 9, 10, 16, 17, 18]).any())
        self.assertEqual(evidence(d, idx, w)[:, :, 0].max(), 0)

    def test_alarms(self):
        a = np.arange(48).reshape(4, 12)
        scores = alarms(a)
        self.assertEqual(scores[0, 1], 7.5)
        record = {"scores": {"model": scores}, "n": 2, "keys": ["x", "y"]}
        scores[2] = scores[1]
        self.assertEqual(decisions(record, "model", 1), {"x": False, "y": True})
        record["keys"] = ["x", "x"]
        with self.assertRaises(ValueError):
            decisions(record, "model", 1)
