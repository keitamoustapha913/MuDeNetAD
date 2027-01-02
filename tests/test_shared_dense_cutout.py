import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_dense_cutout import refine, segment, shrink


class CutoutTests(unittest.TestCase):
    def test_overlap_clips_to_existing_support_without_mutation(self):
        box = np.zeros((20, 30), bool)
        box[5:15, 10:20] = True
        box[7, 17] = False
        heat = np.ones((10, 10), "f")
        heat[:, :5] = -1
        refined = shrink(box, heat, 0)
        self.assertEqual(refined.sum(), 49)
        self.assertEqual(box.sum(), 99)
        self.assertFalse((refined & ~box).any())

    def test_empty_predictions_retain_prior(self):
        for value in (True, False):
            box = np.full((10, 10), value)
            np.testing.assert_array_equal(shrink(box, np.zeros((8, 8), "f"), 0), box)

    def test_refine_preserves_color_and_recount_predictions(self):
        mask = np.ones((24, 24), bool)
        scores = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]])
        field = torch.zeros(3, 2, 24, 24)
        field[2, 1, :5] = 1
        with patch("normal_parts.shared_dense_cutout.segment", return_value=field):
            a, b = list(
                refine(None, 2, 42, 1, 1, {0: mask, 1: mask}, {0: mask}, scores)
            )
        self.assertIs(a[2][0], mask)
        self.assertEqual(a[2][1].sum(), 120)
        self.assertEqual(b[2][1].sum(), 576)

    def test_held_out_crops_never_affect_training(self):
        x = torch.randint(256, (5, 4, 24, 24), dtype=torch.uint8)
        a = segment(x, 2, 7, 3, steps=2)
        x[3:] = 0
        b = segment(x, 2, 7, 3, steps=2)
        self.assertEqual(tuple(a.shape), (5, 2, 24, 24))
        torch.testing.assert_close(a[:3], b[:3])
        self.assertTrue(b.isfinite().all())
