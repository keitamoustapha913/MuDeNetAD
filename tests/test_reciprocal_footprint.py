import unittest

import numpy as np
import torch

from normal_parts import reciprocal_footprint as fp


class FootprintTest(unittest.TestCase):
    def test_partner_cannot_read_its_own_shape(self):
        masks = np.zeros((24, 2, 12, 16), bool)
        masks[:, :, 2:9, 3:9] = True
        masks[::2, :, 9:11, 3:9] = True
        state = torch.get_rng_state()
        model = fp.learn(masks, 42, steps=10)
        desc = fp.describe(masks[:3])
        before = model.predict(desc)
        desc[:, 0] = 0
        after = model.predict(desc)
        np.testing.assert_array_equal(before[:, 0], after[:, 0])
        self.assertFalse(np.array_equal(before[:, 1], after[:, 1]))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_mirrored_coordinates(self):
        a = np.zeros((2, 12, 36), np.uint8)
        a[:, 2:9, 2:11] = 200
        a[:, :, 18:] = a[:, :, :18][:, :, ::-1]
        masks = fp.footprints(a, 100)
        np.testing.assert_array_equal(masks[:, 0], masks[:, 1])
        np.testing.assert_array_equal(fp.describe(masks)[0, 0], [63, 6, 5, 9, 7])

    def test_interpolate_only_internal_gaps_longer_than_healthy(self):
        gap = np.ones((5, 10, 20), bool)
        color = np.zeros(gap.shape, np.uint8)
        color[:, 4:6] = 200
        color[1, :, 6] = 0
        color[2, :, 6:11] = 0
        color[3, :, :10] = 0
        color[4, :, 9] = 0
        out = fp.interruptions(gap, color, 100, 1, 2)
        self.assertEqual(out.sum(), 10)
        self.assertTrue(out[0, 4:6, 6:11].all())

    def test_empty_collection_abstains(self):
        grid = np.zeros((8, 16, 40, 3), np.uint8)
        self.assertEqual(
            fp.refine(grid, grid, grid, 0, 42, grid[:, :, :, 0], np.ones(8, bool)), {}
        )

    def test_transpose_and_unrelated_test_samples(self):
        grid = np.zeros((12, 20, 48, 3), np.uint8)
        grid[:, 6:14, 3:13] = [40, 50, 245]
        grid[:, 6:14, 35:45] = [40, 50, 245]
        grid[:, 9:11, 13:35] = [220, 20, 30]
        test = grid[:2].copy()
        test[0, :, :13] = 0
        test[1, :, 13:35] = 0

        def run(axis, t):
            def orient(a):
                return a.swapaxes(1, 2) if axis else a

            return fp.refine(
                orient(grid),
                orient(grid),
                orient(t),
                axis,
                7,
                orient(np.ones(t.shape[:3], "f")),
                np.ones(len(t), bool),
            )

        expected = run(0, test)
        self.assertIn("partner_span", expected)
        other = run(1, test)
        single = run(0, test[:1])
        for k, maps in expected.items():
            np.testing.assert_allclose(maps, other[k].swapaxes(1, 2), atol=1e-5)
            np.testing.assert_allclose(maps[:1], single[k], atol=1e-5)
