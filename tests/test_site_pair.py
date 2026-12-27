import unittest

import numpy as np

from normal_parts.site_pair import PathView, fit, outline, predict, view


def synthetic(y):
    return PathView(
        np.array([50, 50]),
        np.array([60, 60]),
        np.array([5, 90, 120]),
        30,
        130,
        np.linspace(y, -y, 32),
        5,
    )


class PathTest(unittest.TestCase):
    def test_learns_reversed_order(self):
        normal = [synthetic(v) for v in [-0.3, 0, 0.3] * 24]
        model = fit(normal, 42, steps=150)
        changed = synthetic(0.3)
        changed.path[:] = 0.3
        scores, paths = predict(model, [normal[2], changed])
        self.assertGreater(scores[1, 0], scores[0, 0] + 0.15)
        self.assertLess(paths[1, 0, -1], -0.2)
        self.assertLess(paths[1, 1, 0], -0.2)

    def test_transpose_and_boundaries(self):
        v = synthetic(0)
        paths = np.array([v.path + 0.1, v.path - 0.1])
        a = outline((120, 160), 0, v, paths, 1)
        b = outline((160, 120), 1, v, paths, 1)
        np.testing.assert_array_equal(a.T, b)
        self.assertTrue(a[60, 30:130].all())
        self.assertFalse(a[:, :30].any())
        self.assertFalse(a[:, 130:].any())

    def test_missing_support_abstains(self):
        self.assertIsNone(view(np.zeros((120, 160, 3), np.uint8), 30, 0))

    def test_prediction_has_no_access_to_opposite_attachment(self):
        normal = [synthetic(v) for v in [-0.3, 0, 0.3] * 8]
        model = fit(normal, 7, steps=20)
        a, b = synthetic(0.2), synthetic(0.2)
        b.path[-1] = 0.2
        scores, paths = predict(model, [a, b])
        np.testing.assert_allclose(paths[0, 0], paths[1, 0], atol=1.0e-6)
        np.testing.assert_allclose(scores[:, 3], scores[:, 0] * 50, rtol=1.0e-5)
        np.testing.assert_allclose(scores[:, 4], scores[:, 3] / 5, rtol=1.0e-5)
        self.assertEqual(scores[1, 5], 0.0)

    def test_missing_coverage_and_prior_are_preserved(self):
        from normal_parts.site_pair_results import apply

        old = {"x": {"a": [10, 0, 0], "b": [10, 2, 5]}}
        rec = {
            "n": 10,
            "valid": 8,
            "keys": ["a", "b"],
            "images": {k: {"42_2.0": [8, 10]} for k in "ab"},
            "scores": {s: [[1]] * 10 + [[2], [2]] for s in ("42", "7")},
        }
        args = old, {"x": rec}, "42", 0, 2.0
        self.assertEqual(apply(*args), old)
        rec["valid"] = 9
        self.assertEqual(apply(*args)["x"], {"a": [10, 8, 10], "b": [10, 2, 5]})
        rec["scores"]["7"][10] = [1]
        self.assertEqual(apply(*args), old)
