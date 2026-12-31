import unittest

import numpy as np
import torch

from surface_peak_rank import edit, encode, fit, patches


class SurfacePeakRankTest(unittest.TestCase):
    def test_patch_centers_use_row_then_column(self):
        image = np.arange(96 * 96, dtype="B").reshape(96, 96)
        bank = np.repeat(image[None, :, :, None], 3, axis=-1)
        p = patches(bank, np.array([[20, 30], [50, 32]]), np.array([1]))
        self.assertEqual(p.shape, (1, 33, 33, 3))
        self.assertEqual(p[0, 16, 16, 0], image[50, 32])

    def test_constant_surface_has_no_edge_artifacts(self):
        batch = np.full((2, 33, 33, 3), 98, "B")
        x = encode(batch)
        self.assertTrue(torch.equal(x[:, 3:], torch.zeros_like(x[:, 3:])))

    def test_edit_preserves_the_unedited_view(self):
        im = np.full((96, 96, 3), 144, "B")
        rng = np.random.default_rng(42)
        for _ in range(10):
            changed, control = edit(im, rng)
            self.assertTrue((control == 144).all())
            self.assertFalse(np.array_equal(changed, control))
        self.assertTrue((im == 144).all())

    def test_scorer_is_rotation_invariant_and_preserves_rng(self):
        bank = np.random.default_rng(7).integers(0, 255, (4, 96, 96, 3), dtype="B")
        selected = bank[:, 20:53, 20:53]
        labs = np.array([0, 1, 1, 0])
        state = torch.get_rng_state()
        score = fit(bank, selected, labs, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            score(selected, labs), score(np.rot90(selected, 1, (1, 2)), labs), atol=1e-6
        )
