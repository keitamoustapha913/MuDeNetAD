import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_interleaving import Interleaving, Pair, inversions


class InterleavingTests(unittest.TestCase):
    def setUp(self):
        self.a = np.indices((16, 18))[1] < 9
        self.b = ~self.a
        (self.pair,) = Pair.adjacent([self.a, self.b])
        self.normal = np.stack([self.a, self.b], axis=2).astype("f")

    def test_strict_order_excludes_ties(self):
        first = np.array([1, 1, 3, 7])
        second = np.array([0, 2, 3, 3])
        self.assertEqual(
            inversions(first, second, 8), (first[:, None] < second).sum() / 64
        )

    def test_rotation_and_absence(self):
        swapped = self.normal[:, :, ::-1]
        (rotated,) = Pair.adjacent([self.a.T, self.b.T])
        np.testing.assert_allclose(
            rotated.scores(swapped.transpose(1, 0, 2)), self.pair.scores(swapped)
        )
        self.assertTrue((self.pair.scores(swapped) > 0).all())
        self.assertFalse(self.pair.scores(self.normal).any())
        self.assertFalse(self.pair.scores(np.zeros_like(self.normal)).any())

    def test_skip_separated_regions(self):
        far = self.b.copy()
        far[:, :12] = False
        self.assertEqual(list(Pair.adjacent([self.a, far])), [])

    @patch("normal_parts.site_interleaving.probabilities")
    def test_requires_existing_region_and_preserves_input(self, predict):
        ref = SimpleNamespace(masks=[self.a, self.b], model=None)
        predict.return_value = self.normal
        check = Interleaving.learn(ref, [None])
        predict.return_value = self.normal[:, :, ::-1]
        self.assertTrue(check.options(None, self.a)[-1].all())
        self.assertFalse(self.a.all())
        partial = self.a.copy()
        partial[1, 1] = False
        self.assertIs(check.options(None, partial)[-1], partial)
