import unittest

import numpy as np
import torch

from normal_parts.fixed_detail import (
    FixedDetail,
    features,
    mass,
    planes,
    reference,
    samples,
)


class TestDetail(unittest.TestCase):
    def test_polarity(self):
        ref = np.array([[80, 30, 4, 5], [175, -30, 4, 5]], "f")
        x = np.array([[50, 0], [205, 0]], "f")
        a, b = features(x, ref)
        np.testing.assert_array_equal(a, b)

    def test_flat(self):
        im = np.ones((40, 60, 3), np.uint8) * 42
        train = np.stack([planes(im)] * 3)
        ref = reference(train)
        self.assertIsNone(samples(train, ref, 7))
        check = FixedDetail(ref, torch.nn.Linear(8, 1), [im])
        self.assertEqual(check.predict(im), {})

    def test_line(self):
        im = np.zeros((80, 80, 3), np.uint8)
        im[:, 40:45] = 200
        ref = reference(np.stack([planes(im)] * 3))
        check = FixedDetail(ref, torch.nn.Linear(8, 1), [im])
        blank = im.copy()
        blank[20:60, 40:45] = 0
        mask = check.predict(blank)["contrast"]
        self.assertTrue(mask[30, 42])
        self.assertFalse(mask[7, 42])

    def test_mass(self):
        x = np.array([[1, 2, -1, 6], [1, 1, -1, 0]], "f")
        np.testing.assert_array_equal(mass(x), [[5, 5, 0, 6], [5, 5, 0, 0]])
