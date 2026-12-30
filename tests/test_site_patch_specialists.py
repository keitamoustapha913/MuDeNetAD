import unittest

import numpy as np
import torch

from normal_parts import site_patch_specialists as sp


class SpecialistTest(unittest.TestCase):
    def test_partition_keeps_all_clean_controls(self):
        idx = torch.arange(192)
        data = [(idx, idx + 10)]
        color, mask = sp.subset(data, "colors")[0]
        moved, second = sp.subset(data, "moves")[0]
        self.assertEqual(len(color), 96)
        self.assertEqual(len(moved), 144)
        self.assertEqual(set(color.tolist()) & set(moved.tolist()), set(range(48)))
        self.assertEqual(set(color.tolist()) | set(moved.tolist()), set(range(192)))
        self.assertTrue(torch.equal(mask, color + 10))
        self.assertTrue(torch.equal(second, moved + 10))
        self.assertTrue((color[48:] % 3 == 0).all())
        with self.assertRaises(ValueError):
            sp.subset([(idx[:48], idx[:48])], "colors")

    def test_median_blocks_persistent_positive_bridge(self):
        data = np.full((4, 12, 12), -1, dtype="f")
        data[:3, 6, 6] = [2, 2, 6]
        data[-1, 6, 2:10] = 1
        seeds = np.zeros((1, 12, 12), bool)
        seeds[:, 6, 2] = True
        pred = sp.grow(data, 3, seeds)
        self.assertEqual(pred.sum(), 4)
        self.assertTrue(pred[0, 6, 5])
        self.assertFalse(pred[0, 6, 9])

    def test_disagreement_does_not_initiate_majority_mask(self):
        fields = torch.zeros((3, 12, 20, 20))
        clean = np.full((3, 20, 20), -1, dtype="f")
        color = clean.copy()
        color[2, 5:12, 5:12] = 2
        pred = sp.variants(fields, clean, color, clean, 2)
        self.assertEqual(pred.shape, (1, 8, 20, 20))
        self.assertTrue(pred[0, 2].any())
        self.assertTrue(pred[0, 6].any())
        self.assertFalse(pred[0, 7].any())
        self.assertFalse(pred[0, 0].any())
