import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.zone_extent import ZoneExtent, example


class ZoneExtentTest(unittest.TestCase):
    def setUp(self):
        self.model = ZoneExtent()
        self.image = np.zeros((112, 112, 3), "uint8")
        self.image[5:20, 5:20] = 200
        self.mask = np.zeros((112, 112), bool)
        self.mask[50:60, 50:60] = True
        self.model.regions = [(0, 0, 112)]
        self.model.background = np.zeros_like(self.image)
        self.model.color = np.full(3, 200.0)
        self.model.radius = 10
        self.model.typical = 200
        self.model.minimum = 200
        self.model.net = Mock()

    def test_synthetic_inputs_have_matching_shapes_and_no_mutation(self):
        im = self.image.copy()
        im[self.mask] = 255
        row = (im, self.model.background, self.mask, np.array([55, 55]))
        before = im.copy()
        for mode in range(16):
            x, y = example((row, [row]), np.random.default_rng(mode), mode)
            self.assertEqual(x.shape, (112, 112, 5))
            self.assertEqual(x.dtype, np.uint8)
            self.assertEqual(y.shape, (112, 112))
            self.assertGreater(y.sum(), 0)
            self.assertLessEqual(y.max(), 1)
        np.testing.assert_array_equal(im, before)

    def test_disconnected_larger_neighbor_is_rejected(self):
        score = torch.full((1, 56, 56), -1.0)
        score[:, 24:32, 24:32] = 1
        score[:, 1:20, 1:20] = 1
        self.model.net.return_value = score
        result = self.model.refine(self.image, self.mask)
        self.assertTrue(result[self.mask].all())
        self.assertFalse(result[15, 15])
        self.assertGreater(result.sum(), self.mask.sum())

    def test_weak_or_absent_overlap_abstains(self):
        score = torch.full((1, 56, 56), -1.0)
        self.model.net.return_value = score
        for n in [0, 26]:
            score[:, :n, :n] = 1
            self.assertIs(self.model.refine(self.image, self.mask), self.mask)

    def test_small_marks_and_missing_sibling_evidence_abstain(self):
        self.assertFalse(self.model.refine(self.image, np.zeros_like(self.mask)).any())
        self.assertIs(self.model.refine(self.model.background, self.mask), self.mask)
        self.model.net.assert_not_called()

    def test_no_normal_parts_abstains(self):
        self.assertIsNone(
            ZoneExtent.learn(
                np.zeros((12, 112, 112, 3), "uint8"), [(0, 0, 112, 112)], 42
            )
        )
