import unittest

import numpy as np
import torch

from normal_parts.shared_dense_compartment import (
    assign,
    example,
    predict,
    repair,
    room,
    synth,
    threshold,
    trainnet,
)


class InteriorTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.zeros((36, 56), int)
        self.ids[5:31, 3:26] = 1
        self.ids[5:31, 29:52] = 2
        self.mask = np.zeros_like(self.ids, bool)
        self.mask[9:16, 6:13] = True
        self.mask[9:16, 36:43] = True

    def test_components_not_pixels(self):
        self.mask[11, 12:31] = True
        where, *_ = assign(self.mask, self.ids, 2)
        np.testing.assert_array_equal(where, [0, 1])
        self.assertFalse(predict(self.mask, self.ids, 2, 100).any())

    def test_empty_tray_excludes_walls(self):
        out = predict(self.mask & False, self.ids, 2, 100)
        np.testing.assert_array_equal(out, self.ids > 0)

    def test_extra_outside(self):
        self.mask[:4, 13:20] = True
        out = predict(self.mask, self.ids, 2, 100)
        np.testing.assert_array_equal(out, self.mask & (self.ids == 0))

    def test_displaced_piece(self):
        self.mask[9:16, 36:43] = False
        self.mask[20:27, 10:17] = True
        out = predict(self.mask, self.ids, 2, 100)
        np.testing.assert_array_equal(out, (self.ids == 2) | self.mask)

    def test_touching(self):
        self.mask[11:13, 12:43] = True
        out = predict(self.mask, self.ids, 2, 100)
        self.assertTrue(out[self.mask].all())

    def test_recover_regions(self):
        score = (self.ids > 0).astype("f")
        size, _, ids = room(score, 2)
        self.assertEqual(size, (self.ids > 0).sum())
        np.testing.assert_array_equal(ids > 0, self.ids > 0)
        self.assertIsNone(room(score, 3))


class CompletionTest(unittest.TestCase):
    def test_hiding_and_reconstruction(self):
        m = np.zeros((80, 80), bool)
        m[24:30, 40:60] = True
        gray = m.astype("B") * 150
        bank = np.stack(list(example(m, gray)))
        sample = synth(bank, 16)
        keep, observed, lost = sample.transpose(1, 0, 2, 3)
        self.assertFalse((keep & lost).any())
        self.assertTrue((keep.sum((1, 2)) > 0).all())
        np.testing.assert_array_equal((keep + lost).sum((1, 2)), 120)
        np.testing.assert_array_equal(keep * 150, observed)
        state = torch.get_rng_state()
        net = trainnet(sample, 42, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        cut, value = threshold(net, sample)
        self.assertTrue(0 < cut < 1 and 0 <= value <= 1)
        self.assertEqual(repair(net, m, gray).shape, m.shape)
