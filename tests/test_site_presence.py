import unittest

import numpy as np

from normal_parts.site_presence import (
    fit,
    intersect,
    measure,
    propose,
    samples,
    shortage,
)


class PresenceTest(unittest.TestCase):
    def test_intersection_can_split_merged_region(self):
        a = np.zeros((20, 20), bool)
        a[:10, :10] = True
        b = np.flip(a, axis=0)
        c = a | b
        pieces = intersect([a, b], [c])
        np.testing.assert_array_equal(pieces, [a, b])
        self.assertEqual(intersect([a], [b]), [])

    def test_absence_requires_normal_minimum(self):
        normal = np.array([[[0, 0.5, 0.5]], [[0.1, 0.2, 0.7]]])
        query = np.array([[[0, 0.05, 0.95]], [[0, 0.2, 0.8]]])
        np.testing.assert_allclose(shortage(normal, query), [[4], [1]])

    def test_single_photo_measurement_independent_of_batch(self):
        train = np.random.default_rng(42).uniform(0, 255, (25, 10, 10, 3)).astype("f")
        mask = np.ones((10, 10), bool)
        net = fit(samples(train, mask), 7, steps=10)
        values = measure(net, train[:3], mask)
        np.testing.assert_allclose(
            values[:1], measure(net, train[:1], mask), atol=1.0e-6
        )
        self.assertEqual(values.shape, (3, 4, 8))

    def test_no_regions_abstains(self):
        x = np.ones((12, 8, 8, 3), "f")
        scores, fields = propose(x, x, 3, [], 7)
        self.assertFalse(scores.any())
        self.assertFalse(fields.any())
        self.assertEqual(fields.shape, (9, 4, 8, 8))

    def test_strict_reference_limit_and_unchanged_inventory(self):
        from normal_parts.site_presence_results import select

        old = {n: {"a": [10, 0, 0], "b": [10, 0, 0]} for n in ("x", "y")}
        records = {
            "n": 2,
            "keys": ["a", "b"],
            "images": {k: {"42_1": [4, 8]} for k in "ab"},
            "scores": {"42": np.full((4, 4), 3.0), "7": np.full((4, 4), 3.0)},
        }
        records["scores"]["7"][2, 1] = 2
        discovery = {
            "x": [{"separation": 0.2}],
            "y": [{"separation": 2, "validation": 1, "stable": 1}],
        }
        result = select(old, dict.fromkeys(old, records), discovery, "42", 1, 2)
        self.assertEqual(result["x"], {"a": [10, 0, 0], "b": [10, 4, 8]})
        self.assertEqual(result["y"], old["y"])

    def test_shortage_needs_confirmation_and_precedes_control(self):
        from normal_parts.site_presence_results import combined

        old = {"x": {k: [8, 0, 0] for k in "abc"}}

        def record(index, value, counts):
            scores = np.zeros((5, 4))
            scores[2:, index] = value
            return {
                "x": {
                    "n": 2,
                    "keys": list("abc"),
                    "images": {k: {"42_" + str(index): counts} for k in "abc"},
                    "scores": {"42": scores, "7": scores},
                }
            }

        data = record(1, [5, 6, 6], [4, 6])
        control = record(0, [2, 2, 1], [3, 7])
        original = record(0, [1.1, 1, 1], [0, 0])
        result = combined(
            old, data, control, original, {"x": [{"separation": 0.2}]}, "42"
        )
        self.assertEqual(result["x"], {"a": [8, 4, 6], "b": [8, 3, 7], "c": [8, 0, 0]})
