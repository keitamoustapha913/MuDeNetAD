import unittest

import numpy as np
import torch

from normal_parts import site_neighbor as nb


class NeighborTest(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((48, 64, 3), "B")
        self.im[:, 32:] = 255
        self.t = nb.frequencies([self.im])
        self.empty = np.zeros(self.im.shape[:2], bool)

    def test_pairs_are_symmetric_and_unseen_pairs_are_rare(self):
        a = self.t.reshape(512, 512)
        np.testing.assert_array_equal(a, a.T)
        self.assertLess(a[0, 511], a[0, 300])
        self.assertLess(a[0, 0], a[0, 511])

    def test_synthetic_marks_repeat(self):
        a = nb.examples([self.im], self.t, 7, 9)
        self.assertTrue(torch.equal(a, nb.examples([self.im], self.t, 7, 9)))
        self.assertEqual(a.shape, (9, 4, 24, 24))
        self.assertFalse(a[::3, 3].any())
        self.assertTrue(a[1, 3].any())

    def test_preserve_nonempty_masks(self):
        model = nb.Neighbor(None, None, None, None, None)
        m = ~self.empty
        self.assertTrue(all(x is m for x in model.options(None, m)))

    def test_no_alarm_equal_to_healthy_limit(self):
        limits = np.array([f.max() for f in nb.scales(self.im, self.t)])
        model = nb.Neighbor(self.t, limits, None, None, None)
        self.assertTrue(
            all(x is self.empty for x in model.options(self.im, self.empty))
        )

    def test_broad_control_does_not_change_final_mask(self):
        model = nb.Neighbor(
            self.t,
            np.array([3, 0, 0, 0]),
            None,
            np.zeros((2, 8, 11, 6)),
            np.zeros((2, 8, 11, 6)),
        )
        broad, compact, final, _ = model.options(self.im, self.empty)
        self.assertTrue(broad.any())
        self.assertFalse(compact.any() or final.any())

    def test_outline_keeps_peak_component(self):
        x = np.zeros((10, 10), "f")
        self.assertFalse(nb.outline(x, x.shape, 0.25).any())
        x[1, 1] = 0.9
        x[7:9, 7:9] = 1
        self.assertEqual(nb.outline(x, x.shape, 0.25).sum(), 4)

    def test_local_reference_distinguishes_familiar_and_novel_material(self):
        clean = np.zeros_like(self.im)
        bank = nb.context(clean)[None]
        held = nb.context(clean + 10)[None]
        self.assertFalse(nb.unfamiliar(bank, held, clean + 15, (0, 0)))
        self.assertTrue(nb.unfamiliar(bank, held, clean + 50, (0, 0)))
