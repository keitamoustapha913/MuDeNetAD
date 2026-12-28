import unittest

import numpy as np
import torch

from normal_parts import reciprocal_surface as surface


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        good = np.zeros((80, 160, 3), np.uint8)
        good[16:64, 16:64, 2] = 255
        good[16:64, 96:144, 2] = 255
        self.good = good
        self.changed = good.copy()
        self.changed[16:64, 96:144] = 180
        self.masks = np.zeros((12, 2, 10, 10), bool)
        self.masks[:, :, 2:8, 2:8] = True

    def test_require_normal_pairing(self):

        def choose(val):
            return surface.candidates(
                [self.good] * 8,
                [val],
                [self.good, self.changed, self.changed],
                False,
                4,
            )

        self.assertEqual(choose(self.good), [(1, 1), (2, 1)])
        self.assertEqual(choose(self.changed), [])

    def test_connected_prefers_overlap_to_size(self):
        active = np.zeros((20, 20), bool)
        active[:10] = True
        active[14:18, 14:18] = True
        prior = np.zeros((10, 10), bool)
        prior[7:9, 7:9] = True
        self.assertEqual(surface.connected(active, prior).sum(), 16)
        self.assertIsNone(surface.connected(~active, prior))

    def test_balanced_rows_and_rng_isolation(self):
        rows = surface.samples([self.good] * 8, self.masks, False, 4, 42)
        self.assertEqual(rows.shape, (16, 64, 17))
        self.assertFalse(rows[::2, :, 0].any())
        self.assertTrue(rows[1::2, :, 0].all())
        state = torch.get_rng_state()
        surface.fit(rows, 42, False, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_vertical_and_horizontal_recover_the_same_end(self):
        # A gray test part has the same luminance as red in the healthy photo.
        self.changed[16:64, 96:144] = 76
        for axis in (True, False):
            a, b = (
                im.swapaxes(0, 1) if axis else im for im in (self.good, self.changed)
            )
            variants = surface.compare([a] * 8, [a], [a, b], self.masks, axis, 4, 42)
            self.assertEqual(
                set(variants),
                {"linear", "neural", "coarse", "direct_linear", "direct_neural"},
            )
            np.testing.assert_array_equal(variants["coarse"][1], (b[:, :, 0] > 0))
            for changes in variants.values():
                self.assertEqual(list(changes), [1])
                mask = changes[1].T if axis else changes[1]
                self.assertTrue(mask[40, 120])
                self.assertFalse(mask[:, :80].any())

    def test_direct_prediction_distinguishes_empty_side_from_lost_color(self):
        changed = self.changed.copy()
        changed[16:64, 96:144] = 76
        missing = changed.copy()
        missing[:, 80:] = 0
        self.masks[9:, 1] = False
        variants = surface.compare(
            [self.good] * 8, [self.good], [changed, missing], self.masks, False, 4, 42
        )
        self.assertFalse(variants["neural"])
        self.assertEqual(list(variants["direct_neural"]), [0])

    def test_largest_measures_competing_regions(self):
        mask = np.zeros((20, 30), bool)
        mask[:5, :4] = True
        mask[10:, 10:] = True
        _, first, second = surface.largest(mask)
        self.assertEqual((first, second), (200, 20))
        self.assertEqual(surface.largest(np.zeros_like(mask)), (None, 0, 0))
