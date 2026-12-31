import unittest

import numpy as np

from normal_parts.repeat_detail import (
    discover,
    features,
    outlines,
    project,
    register,
    support,
)
from normal_parts.repeat_detail_results import compare, select


class RepeatDetailTests(unittest.TestCase):
    def test_feature_sign_and_magnitude(self):
        mu = np.full((2, 2), 100, "f")
        z = features(np.array([[50, 150], [100, 100]], "B"), mu, np.zeros_like(mu))
        self.assertAlmostEqual(z[0, 0, 3], -z[0, 1, 3])
        self.assertEqual(z[0, 0, 4], z[0, 1, 4])

    def test_no_anchor(self):
        self.assertIsNone(discover(np.zeros((10, 120, 160), "B")))
        self.assertFalse(support(np.zeros((65, 65), "f")).any())

    def test_registration_fallback(self):
        p = np.zeros((65, 65), "B")
        q, m = register(p, p)
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(m, np.eye(2, 3))

    def test_map_to_frame(self):
        mask = np.zeros((11, 11), bool)
        mask[5, 5] = True
        m = np.float32([[1, 0, 2], [0, 1, -1]])
        out = project(mask, (30, 10), m, (40, 60))
        self.assertEqual(out.sum(), 1)
        self.assertTrue(out[9, 32])
        self.assertEqual(m[0, 2], 2)

    def test_dilation_nesting(self):
        z = np.zeros((20, 20), "f")
        z[10, 10] = 3
        small, big = outlines(z, 2)
        self.assertTrue((small <= big).all())
        self.assertEqual((small.sum(), big.sum()), (9, 81))

    def test_require_match(self):
        self.assertFalse(any(select([9] * 3, [1] * 3, 0.1, 0.8, 1)))

    def setUp(self):
        self.base = {"k": (10, [[0, 0]])}
        self.record = {
            "limits": [2, 1, 1],
            "floor": 0.8,
            "images": {
                "k": [
                    10,
                    0.7,
                    [3, 2, 1],
                    [[[1, 2], [3, 5]], [[4, 6], [5, 7]], [[0, 0], [0, 0]]],
                ]
            },
        }

    def test_seed_and_fallback(self):
        self.assertEqual(compare(self.base, self.record, 42)["k"][1][-2], [5, 7])
        self.assertEqual(compare(self.base, self.record, 7)["k"][1][-2], [3, 5])

    def test_keep_nonempty(self):
        self.base["k"] = (10, [[0, 10]])
        self.assertTrue(
            all(v == [0, 10] for v in compare(self.base, self.record, 42)["k"][1])
        )

    def test_nested_counts(self):
        self.record["images"]["k"][-1][0][1] = [0, 5]
        with self.assertRaises(ValueError):
            compare(self.base, self.record, 42)

    def test_require_both_checks_for_verified_residual(self):
        self.assertEqual(compare(self.base, self.record, 42)["k"][1][-1], [1, 2])
        self.assertEqual(compare(self.base, self.record, 7)["k"][1][-1], [0, 0])
        self.record["images"]["k"][2][0] = 2
        self.assertEqual(compare(self.base, self.record, 42)["k"][1][-1], [0, 0])

    def test_inference_without_labels(self):
        from normal_parts.repeat_detail import localize

        field = np.zeros((21, 21), "f")
        field[10, 10] = 4

        def measure(im):
            return [field, field, field * 0], (35, 40), np.eye(2, 3, dtype="f"), 0.9

        im = np.zeros((80, 80), "B")
        old = np.zeros_like(im, bool)
        mask = localize(im, old, measure, [3, 2, 2], 0.8, 1)
        self.assertTrue(mask[40, 35])
        self.assertEqual(mask.sum(), 9)
        self.assertIs(localize(im, old, measure, [3, 2, 2], 0.8, 2), old)
        self.assertIs(localize(im, mask, measure, [3, 2, 2], 0.8, 2), mask)
