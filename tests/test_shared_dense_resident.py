import unittest

import numpy as np
import torch

from normal_parts.shared_dense_resident import (
    bank,
    examples,
    fit,
    hull,
    largest,
    normalize,
    outline,
    remainder,
    rotate,
    solidity,
)


class ShapeReviewTest(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((62, 78), bool)
        self.body[18:23, 12:31] = True
        self.body[14:27, 12:15] = True
        self.body[15:26, 28:31] = True

    def test_fill(self):
        full = hull(self.body)
        self.assertTrue(full[self.body].all())
        self.assertGreater(full.sum(), self.body.sum())
        self.assertLess(solidity(self.body), solidity(full))
        self.assertFalse(hull(self.body & False).any())

    def test_normalization(self):
        x = normalize(self.body)
        self.assertEqual(x.shape, (33, 33))
        np.testing.assert_allclose(x, normalize(np.rot90(self.body)), atol=0.05)
        np.testing.assert_allclose(x, normalize(np.roll(self.body, 7, axis=1)))
        self.assertFalse(normalize(self.body & False).any())

    def test_largest(self):
        mask = self.body.copy()
        mask[:2, :2] = True
        np.testing.assert_array_equal(largest(mask), self.body)

    def test_pair(self):
        patterns = bank(rotate(self.body, 41))
        other = np.zeros_like(self.body)
        other[35:42, 39:59] = True
        pair = self.body | other
        extra = remainder(pair, outline(pair), patterns, self.body.sum())
        np.testing.assert_array_equal(extra, other)
        self.assertIsNone(
            remainder(self.body, outline(self.body), patterns, self.body.sum())
        )
        self.assertIsNone(
            remainder(self.body, outline(pair), patterns, self.body.sum())
        )

    def test_empty_training(self):
        with self.assertRaises(ValueError):
            examples([self.body & False])

    def test_rng_and_shape(self):
        typical, template, groups = examples([self.body])
        self.assertEqual(typical, self.body.sum())
        self.assertEqual(template.shape, (41, 41))
        old = torch.get_rng_state()
        a, b = [fit(groups[1], 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(old, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
