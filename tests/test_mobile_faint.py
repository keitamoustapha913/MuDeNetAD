import unittest

import numpy as np

from normal_parts.mobile_faint import coherent


class FaintTexture(unittest.TestCase):
    def test_require_connected_aligned_support(self):
        f = np.zeros((5, 8, 4), "f")
        f[1, :3] = [0, 8, 220, 4]
        f[1, 3] = [1, -8, 220, 4]
        f[1, 4] = [8, 0, 220, 4]
        f[1, 6:] = [0, 8, 220, 4]
        eligible = np.ones(f.shape[:2], bool)
        score, core, close = coherent(f, eligible)
        self.assertEqual(score, 4)
        self.assertTrue(core[1, :4].all())
        self.assertFalse(close[1, 4])
        self.assertFalse(core[1, 6])
        eligible[1, 1] = False
        self.assertEqual(coherent(f, eligible), (0, None, None))

    def test_reject_weak_slow_or_uncertain_patterns(self):
        for v in ([0, 8, 100, 6], [1, 1, 300, 6], [8, 0, 300, 2]):
            f = np.tile(np.float32(v), (5, 5, 1))
            self.assertEqual(coherent(f, np.ones((5, 5), bool))[0], 0)
