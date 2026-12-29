import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_cell_extensions as ext


class ExtensionsTest(unittest.TestCase):
    def setUp(self):
        self.bank = ext.paths()
        self.image = np.full((55, 53, 3), 28, "B")
        self.axis = np.array([1.0, 0.0])
        self.origin = np.array([60.0, 60.0])
        self.color = (65, 90, 120)

    def outline(self, axis=None, extent=56):
        if axis is None:
            axis = self.axis
        return ext.outline(
            (self.image, self.origin, axis), (130, 130), 1, self.bank, extent
        )

    def test_straight_and_empty_ends_do_not_trigger(self):
        self.assertIsNone(self.outline())
        cv.line(self.image, (10, 27), (44, 27), self.color, 2)
        self.assertIsNone(self.outline())

    def test_bend_includes_expected_and_observed_locations(self):
        cv.line(self.image, (10, 27), (21, 27), self.color, 2)
        cv.line(self.image, (21, 27), (38, 40), self.color, 2)
        mask = self.outline()
        self.assertTrue(mask[60, 108])
        self.assertTrue(mask[71, 108])
        self.assertFalse(mask[60, 60])

    def test_break_uses_axis_and_learned_length(self):
        cv.line(self.image, (10, 27), (22, 27), self.color, 2)
        mask = self.outline(np.array([0.0, -1.0]), 50)
        self.assertTrue(mask[16, 60])
        self.assertFalse(mask[5, 60])
        self.assertFalse(mask[35, 60])

    def test_inspects_both_ends_of_a_rotated_object(self):
        image = np.zeros((120, 120, 3), "B")
        cv.fillConvexPoly(
            image, cv.boxPoints(((60, 60), (40, 14), 35)).astype("i"), (0, 0, 255)
        )
        table = np.zeros(512)
        table[7] = 1
        left, right = list(ext.ends(image, table, 1))
        np.testing.assert_allclose(left[2], -right[2])
        np.testing.assert_allclose(left[1], right[1])
        self.assertEqual(left[0].shape, (55, 53, 3))

    def test_requires_consistent_normal_examples(self):
        self.assertIsNone(ext.fit(np.stack([self.image] * 40), steps=1))

    def test_fit_is_repeatable_and_preserves_rng(self):
        cv.line(self.image, (10, 27), (44, 27), self.color, 2)
        batch = np.stack([self.image] * 40)
        state = torch.get_rng_state()
        net, length = ext.fit(batch, steps=2)
        other, second = ext.fit(batch, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(length, second)
        self.assertGreater(length, 50)
        np.testing.assert_array_equal(
            ext.predict(net, batch), ext.predict(other, batch)
        )
