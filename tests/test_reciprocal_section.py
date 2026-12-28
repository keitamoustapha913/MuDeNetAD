import unittest

import numpy as np
import torch

from normal_parts import reciprocal_section as section


class SectionTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((48, 160, 3), np.uint8)
        image[20:28, :, 1] = 180
        self.train = np.repeat(image[None], 10, axis=0)
        self.photos = self.train[:3].copy()
        self.photos[1, :, 75:91] = 0
        self.photos[2, 34:42, :, 1] = 180
        self.gap = np.zeros((15, 6, 20), bool)
        self.gap[:, :, 3:-3] = True

    def compare(self, axis=0):
        def orient(a):
            return a.swapaxes(1, 2) if axis else a

        return section.compare(
            orient(self.train),
            orient(self.train[:2]),
            orient(self.photos),
            self.gap,
            axis,
            np.ones(3, bool),
            42,
        )

    def test_native_bounds_and_recovery(self):
        state = torch.get_rng_state()
        controls = self.compare()
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for updates in controls.values():
            self.assertNotIn(0, updates)
            self.assertTrue(updates[1][22:26, 76:90].all())
            self.assertFalse(updates[1][:, :65].any())
            self.assertTrue(updates[2][22, 90] and updates[2][37, 90])
            self.assertFalse(updates[2][31, 90])
            self.assertFalse(updates[2][:, :24].any())

    def test_orientation(self):
        a, b = self.compare(), self.compare(1)
        for label in a:
            for i, mask in a[label].items():
                np.testing.assert_array_equal(mask, b[label][i].T)

    def test_eligibility_and_no_test_calibration(self):
        out = section.compare(
            self.train,
            self.train[:2],
            self.photos,
            self.gap,
            0,
            np.array([True, False, True]),
            7,
        )
        self.assertEqual(list(out["range"]), [2])
        self.assertEqual(list(out["neural"]), [2])

    def test_no_visible_span(self):
        self.assertIsNone(section.trace(self.photos[0], ~np.ones_like(self.gap[0]), 0))
        self.assertIsNone(section.trace(np.zeros_like(self.photos[0]), self.gap[0], 0))
