import unittest
from unittest.mock import patch

import numpy as np

from context_weave_edge import features, refine
from context_weave_edge_report import checked, update


class EdgeTest(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((32, 32), bool)
        self.base[5:15, 5:15] = True
        self.a = self.base.copy()
        self.a[5, :] = False
        self.im = np.full((32, 32, 3), 120, np.uint8)

    def test_constant(self):
        z = features(self.im, self.base, self.a, self.base & ~self.a)
        self.assertEqual(z.shape, (10, 33))
        self.assertTrue(np.isfinite(z).all())

    @patch("context_weave_edge.predict")
    def test_both_required(self, predict):
        predict.side_effect = [np.zeros(10), np.arange(10) / 100]
        result = refine([None, None], self.im, self.base, self.a, self.a)
        self.assertEqual(result.sum(), 95)
        self.assertEqual(self.base.sum(), 100)
        self.assertTrue(result[self.a].all())

    @patch("context_weave_edge.predict")
    def test_no_spatial_support(self, predict):
        self.assertIs(refine([], self.im, self.base, ~self.a, ~self.a), self.base)
        predict.assert_not_called()

    def test_replay(self):
        original = {"a": [10, 7, 10]}
        hist = {"a": [[10, 3, 0, 0, 0, 0, 0, 7], [3, 1, 0, 0, 0, 0, 0, 6]]}
        rows = {"a": [[[1, 1, 1, 0, 0], [0, 0, 1, 0, 0]]] * 4}
        checked(original, hist, rows)
        self.assertEqual(update(original, rows, 0, 2)["a"], [10, 7, 8])
        with self.assertRaises(ValueError):
            checked(original, hist, {})

    def test_five_product_replay(self):
        from context_weave_edge_report import results

        rows = {
            (name, limit): scores
            for name, limit, product, *scores in results()
            if product == "all"
        }
        base = rows["both", 0]
        updated = rows["both", 0.05]
        self.assertEqual(updated[:6], [23, 18, 5, 15, 0, 417])
        self.assertEqual(updated[-1], 15)
        self.assertEqual(base[6] - updated[6], 192)
        self.assertEqual(base[7] - updated[7], 1763)
        for key in ("42", "7", "both", "mean"):
            self.assertGreater(rows[key, 0.05][8], base[8])
