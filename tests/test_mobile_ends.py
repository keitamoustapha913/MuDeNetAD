import unittest

import numpy as np
import torch

from normal_parts.mobile_ends import ends, fit_ends, locate, masks


def row(reverse=False, length=80):
    strip = np.zeros((51, length + 1), "B")
    strip[:, :20] = 120
    if reverse:
        strip = strip[:, ::-1]
    return (
        np.array([120 if reverse else 40, 50]),
        np.array([-1 if reverse else 1, 0]),
        length,
        strip,
        0,
    )


class EndTest(unittest.TestCase):
    def setUp(self):
        self.ratio = np.array([2, 3, 10])
        self.net = torch.nn.Linear(72, 1)
        torch.nn.init.constant_(self.net.weight, 0.01)
        torch.nn.init.constant_(self.net.bias, -1)

    def test_alignment(self):
        np.testing.assert_array_equal(ends(row()), ends(row(True))[::-1])

    def test_missing_support(self):
        for rows in ([row()], [row(), row()], [row(length=100), row(True, length=100)]):
            self.assertIsNone(locate(rows, self.net, [50], self.ratio))

    def test_present_head(self):
        torch.nn.init.constant_(self.net.bias, -0.05)
        self.assertIsNone(locate([row(), row(True)], self.net, [50], self.ratio))

    def test_prediction_invariant_to_order(self):
        for rows in ([row(), row(True)], [row(True), row()]):
            match = locate(rows, self.net, [50], self.ratio)
            selected, both = masks((100, 160), match, self.ratio)
            self.assertTrue(selected[50, 30])
            self.assertFalse(selected[50, 130])
            self.assertTrue(both[50, 130])
            self.assertFalse((selected & ~both).any())

    def test_insufficient_examples(self):
        self.assertIsNone(fit_ends([[row()]], [40], 42))
        blank = row()
        blank[3].fill(0)
        self.assertIsNone(fit_ends([[blank] * 15], [40], 42))
