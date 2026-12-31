import unittest

import numpy as np

from normal_parts.surface_coherence import choose, describe, examples, outline
from normal_parts.surface_coherence_results import compare


class SurfaceTests(unittest.TestCase):
    def test_opposing_edges_have_common_axis(self):
        image = np.zeros((51, 51, 3), "B")
        image[:, 23:26] = 200
        a = describe(image, True)
        self.assertEqual(a.shape, (17, 17, 40))
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(a[8, 8, 13], 0.9)
        self.assertLess(a[8, 8, 12], 0.05)
        np.testing.assert_array_equal(describe(image), a[:, :, :28])

    def test_outlines_are_nested_and_exclude_disconnected_peaks(self):
        a = np.zeros((5, 5), "f")
        a[1, 1:3] = [1, 0.4]
        a[4, 4] = 0.9
        mask = np.ones((15, 15), bool)
        mask[4, 4] = False
        small, large = [outline(a, mask, t) for t in (0.6, 0.3)]
        self.assertFalse((small & ~large).any())
        self.assertGreater(large.sum(), small.sum())
        self.assertFalse(large[4, 4])
        self.assertFalse(large[-1, -1])

    def test_small_input_rejected(self):
        with self.assertRaises(ValueError):
            examples([], np.ones((50, 50), bool))

    def test_margin_and_previous_decisions_match_live_rule(self):
        for val in (1.05, 1.06):
            for prior in (0, 1):
                key = "a"
                base = {key: (8, [[prior, prior]])}

                def record(r, h, key=key):
                    return {
                        s: {"limit": 1, "images": {key: [r, 8, [[h - 1, 4], [h, 8]]]}}
                        for s in ("42", "7")
                    }

                result = compare(base, record(val, 4), record(2, 2), 42)[key][1]
                gray = val, 1, [3, 4]
                color = 2, 1, [1, 2]
                for i in [0, 1]:
                    prev = np.array(prior)
                    self.assertEqual(choose(prev, gray, color, i), result[i - 2][0])
        self.assertFalse(choose(np.array(0), None, None))

    def test_reject_incomplete_evidence(self):
        with self.assertRaises(ValueError):
            compare({}, None, {}, 42)
        with self.assertRaises(ValueError):
            compare({}, {"42": {}}, {}, 42)

    def test_verify_requires_equal_decisions_and_counts(self):
        from copy import deepcopy

        from normal_parts.surface_coherence import verify

        original = {
            "a": {
                s: {"limit": 1.0, "images": {"k": [1.05, 9, [[2, 4], [4, 6]]]}}
                for s in ("42", "7")
            }
        }
        candidate = deepcopy(original)
        row = candidate["a"]["7"]["images"]["k"]
        row[0] -= 1e-6
        verify(candidate, original)
        row[0] += 2e-6
        with self.assertRaises(ValueError):
            verify(candidate, original)
        row[0] = 1.05
        row[2][1][0] += 1
        with self.assertRaises(ValueError):
            verify(candidate, original)
