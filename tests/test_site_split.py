import unittest

import numpy as np

from normal_parts.site_split import Split, examples, pair


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((80, 120), "f")
        self.p[40, 30] = 1
        self.p[40, 80] = 0.25
        self.c = np.full(self.p.shape, 120, "f")
        self.prior = np.zeros_like(self.p, bool)
        self.model = Split(None, None, 40, 90, np.array([0.9, 50]))

    def test_weaker_peak_controls_pair(self):
        score, pts, low = pair(self.c, self.p, 40)
        self.assertEqual(score, 60)
        self.assertEqual(low, 120)
        self.assertEqual(set(map(tuple, pts)), {(40, 30), (40, 80)})
        self.assertIsNone(pair(self.c, self.p, 60)[1])
        self.assertIsNone(pair(self.c, self.p, 20)[1])

    def test_surface_between_peaks(self):
        _, both, final = self.model.review(self.c, self.p, self.prior)
        self.assertEqual(final.sum(), 2)
        np.testing.assert_array_equal(both, final)
        self.c[:, 50:60] = 10
        _, both, final = self.model.review(self.c, self.p, self.prior)
        self.assertEqual(both.sum(), 2)
        self.assertFalse(final.any())

    def test_skip_missing_and_existing(self):
        self.assertIsNone(Split.learn(None, [], [], 42))
        self.assertIsNone(pair(self.c, self.p * 0, 40)[1])
        self.prior[5, 5] = True
        self.assertTrue(
            all(m is self.prior for m in self.model.options(None, self.prior))
        )

    def test_repeatable_synthetic_targets(self):
        train = [np.full((80, 120, 3), 130, "B")]
        a = examples(train, self.c > 0, 7, 6)
        np.testing.assert_array_equal(a, examples(train, self.c > 0, 7, 6))
        self.assertFalse(a[::3, -1].any())
        self.assertTrue(a[1, -1].any())
