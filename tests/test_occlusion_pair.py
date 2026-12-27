import unittest

import numpy as np

from normal_parts.occlusion_pair import describe, examples
from normal_parts.occlusion_results import paired, select, train


class OcclusionTest(unittest.TestCase):
    def test_examples_are_paired_and_deterministic(self):
        field = np.ones((23, 25, 2), "f")

        def simulate():
            return examples([field], field, field, np.random.default_rng(42), 4)

        samples = simulate()
        np.testing.assert_array_equal(samples, simulate())
        self.assertEqual(samples.shape, (4, 3, 32))
        self.assertTrue((samples[:, 2, 0] < samples[:, 0, 0]).all())
        self.assertTrue((field == 1).all())

    def test_context_outside_mask(self):
        field = np.ones((30, 30, 2), "f")
        inside = np.zeros((30, 30), bool)
        inside[9:20, 9:20] = True
        a = describe(field, field, field, inside)
        b = describe(field * inside[..., None], field, field, inside)
        np.testing.assert_array_equal(a[:16], b[:16])
        self.assertFalse(np.array_equal(a[16:], b[16:]))

    def test_empty_batch(self):
        score = train(np.ones((4, 3, 32), "f"), 42)
        self.assertEqual(score(np.empty((0, 32))).shape, (0,))

    def test_strict_calibration(self):
        rows = {"a": {"b": (80, 40, 12000)}}
        records = {"a": ([[1, 1, 1, 1]], {"b": [3, 1, 1, 1, 80, 10, 100]})}
        scores = {"a": [([[1, 2, 9]], {"b": 2})]}
        self.assertEqual(select(rows, records, scores, 0, 1), rows)
        scores["a"][0][1]["b"] = 3
        self.assertEqual(select(rows, records, scores, 0, 1)["a"]["b"], (80, 10, 100))

    def test_require_both_scores_and_validation_support(self):
        rows = {"a": {"b": (80, 40, 12000)}}
        archive = {
            s: {"a": ([[1, 1, 1, 1]], {"b": [3, 1, 1, 1, 80, 10, 100]})}
            for s in ("42", "7")
        }
        scores = {s: {"a": [None, None, [0.1, 2, {"b": [0.2, 2]}]]} for s in archive}
        self.assertEqual(paired(rows, archive, scores, "42")["a"]["b"], (80, 10, 100))
        for value in ([0.1, 1], [0.3, 2.1]):
            scores["7"]["a"][2][2]["b"] = value
            self.assertEqual(paired(rows, archive, scores, "42"), rows)
        scores["7"]["a"][2][2].clear()
        with self.assertRaises(ValueError):
            paired(rows, archive, scores, "42")
