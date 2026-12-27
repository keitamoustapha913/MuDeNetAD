import unittest

import numpy as np

from normal_parts.site_density import deficits, fields, fit, membership
from normal_parts.site_density_results import apply


class DensityTest(unittest.TestCase):
    def test_learn_missing_material(self):
        rng = np.random.default_rng(42)
        train = rng.normal(0, 0.1, (24, 12, 12, 3)).astype("f")
        a = np.zeros((12, 12), bool)
        a[1:5, 1:5] = True
        b = np.flip(a, (0, 1))
        train[:, a, 0] += 1
        train[:, b, 1] += 1
        masks = [a, b]
        model = fit(train, masks, 42, steps=80)
        changed = train[:1].copy()
        changed[:, a] = changed[:, b]
        scores = deficits(
            membership(model, train, masks), membership(model, changed, masks)
        )
        self.assertGreater(scores[0, 0], 2)
        self.assertLessEqual(scores[0, 1], 1.01)

    def test_union(self):
        masks = [np.eye(9, dtype=bool), np.fliplr(np.eye(9, dtype=bool))]
        out = fields(masks, np.array([[3.0, 2.0], [3.0, 1.0]]), 0.5)
        self.assertTrue(out[0, 0, 8])
        self.assertFalse(out[1, 0, 8])
        self.assertTrue(out[1, 0, 0])

    def test_constant(self):
        x = np.ones((4, 2))
        np.testing.assert_array_equal(deficits(x, x), np.zeros_like(x))

    def test_require_same_region(self):
        old = {"x": {"a": [10, 3, 8]}}
        data = {
            "x": {
                "images": {"a": {"42_0.5": [8, 10]}},
                "keys": ["a"],
                "scores": {"42": [[3, 0]], "7": [[0, 3]]},
            }
        }
        self.assertEqual(apply(old, data, "42", 1.5, 0.5), old)
        data["x"]["scores"]["7"] = [[3, 0]]
        self.assertEqual(apply(old, data, "42", 1.5, 0.5)["x"]["a"], [10, 8, 10])

    def test_two_missing_regions(self):
        import torch

        from normal_parts.site_density import proposals

        a = np.zeros((20, 20), bool)
        a[1:9, 1:9] = True
        b = np.flip(a, (0, 1))
        x = np.zeros((5, 20, 20, 3), "f")
        x[:4, a, 1] = 8
        x[:4, b, 2] = 8
        x[4, :, :, 0] = 8
        model = (torch.nn.Identity(), torch.tensor(0.0), torch.tensor(1.0))
        _, active, full, local = proposals(model, x, [a, b], 4)
        self.assertTrue(active.all())
        for field in (full, local):
            self.assertTrue(field[0, 4, 4])
            self.assertTrue(field[0, 15, 15])
            self.assertFalse(field[0, 1, 18])

    def test_broad_requires_consistent_strength_or_multiple_regions(self):
        from normal_parts.site_density import broad

        result = broad(
            [[12, 0], [12, 0], [5, 4]],
            [[6, 0], [11, 0], [5, 4]],
            [[1, 0], [1, 0], [1, 1]],
        )
        self.assertEqual(result.tolist(), [False, True, True])
