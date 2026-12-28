import unittest

import numpy as np
import torch

from normal_parts import site_scar as scar


class ScarTest(unittest.TestCase):
    def setUp(self):
        self.empty = np.zeros((80, 80), bool)
        self.im = np.full((80, 80, 3), 120, "B")
        self.model = scar.Scar(None, None, None, 31, np.ones(3), 0.75)

    def test_synthetic_pairs_include_unmodified_crops(self):
        data = scar.examples([self.im], ~self.empty, 42, 8)
        self.assertTrue(torch.equal(data, scar.examples([self.im], ~self.empty, 42, 8)))
        self.assertEqual(data.shape, (8, 8, 40, 40))
        self.assertFalse(data[::4, -1].any())
        self.assertTrue(data[1, -1].any())

    def test_no_group_or_existing_warning(self):
        self.assertIsNone(scar.Scar.learn(None, [self.im], [self.im], 7))
        prior = ~self.empty
        self.assertTrue(all(a is prior for a in self.model.options(None, prior)))

    def test_support_must_be_at_peak(self):
        p = self.empty.astype("f")
        p[3, 4] = 2
        f = p.copy()
        f[3, 4] = 0.7
        f[7, 7] = 2
        self.assertFalse(self.model.review([p, f, p], self.empty)[-1].any())
        f[3, 4] = 0.8
        self.assertTrue(self.model.review([p, f, p], self.empty)[-1][3, 4])

    def test_equal_to_healthy_limit_is_clear(self):
        f = np.ones_like(self.empty, "f")
        self.assertTrue(
            all(a is self.empty for a in self.model.review([f] * 3, self.empty))
        )

    def test_only_connected_peak_is_retained(self):
        f = self.empty.astype("f")
        f[1:4, 1:4] = 0.8
        f[15:17, 15:17] = 1
        self.assertEqual(scar.outline(f).sum(), 4)
