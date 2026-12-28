import unittest

import numpy as np

from normal_parts.site_fine_support import FineSupport


class FineSupportTests(unittest.TestCase):
    def setUp(self):
        self.base = np.full((64, 80, 3), 100, np.uint8)
        self.check = FineSupport.learn([self.base] * 3, [self.base] * 2)
        self.prior = np.zeros((64, 80), bool)
        self.prior[:, 10:60] = True

    def test_constant_region_and_local_change(self):
        source = self.base.copy()
        source[24:32, 24:32] = 190
        source[40:48, 65:73] = 190
        before = self.prior.copy()
        for m in self.check.options(source, self.prior, before, before):
            self.assertTrue(m[28, 28])
            self.assertFalse(m[5, 20])
            self.assertFalse((m & ~before).any())
        np.testing.assert_array_equal(before, self.prior)

    def test_same_size_displaced_warning_is_preserved(self):
        other = np.roll(self.prior, 1, axis=1)
        for a, b in [(other, self.prior), (self.prior, other)]:
            for m in self.check.options(None, self.prior, a, b):
                self.assertIs(m, self.prior)

    def test_healthy_thresholds_are_nested(self):
        rng = np.random.default_rng(42)
        frames = rng.integers(0, 256, (10, 64, 80, 3), dtype=np.uint8)
        check = FineSupport.learn(frames[:6], frames[6:9])
        wide, tight, mid = check.options(frames[9], self.prior, self.prior, self.prior)
        self.assertFalse((tight & ~mid).any())
        self.assertFalse((mid & ~wide).any())
