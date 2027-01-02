import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import shared_lattice as lattice


class LatticeTests(unittest.TestCase):
    def setUp(self):
        tile = np.random.default_rng(42).integers(256, size=(16, 16, 3), dtype="B")
        self.image = np.tile(tile, (8, 8, 1))

    def test_discovery(self):
        offsets = lattice.discover([self.image])
        self.assertEqual(np.linalg.matrix_rank(offsets), 2)
        self.assertTrue(all(u % 16 == v % 16 == 0 for u, v in offsets))
        self.assertEqual(lattice.discover([np.zeros_like(self.image)]), [])
        self.assertEqual(lattice.discover([self.image[:64]]), [])

    def test_neighbor_prediction_and_control(self):
        g, ref, error, color = lattice.pattern(
            self.image, [(16, 0), (0, 16)]
        ).transpose(2, 0, 1)
        np.testing.assert_array_equal(g, ref)
        self.assertFalse(error.any())
        plain = lattice.pattern(self.image, [])
        np.testing.assert_array_equal(plain[:, :, 0], g)
        np.testing.assert_array_equal(plain[:, :, 3], color)
        self.assertFalse(plain[:, :, 1:3].any())

    def test_edits(self):
        im = self.image[:80].copy()
        for seed in range(5):
            edited, mask = lattice.perturb(im, np.random.default_rng(seed))
            self.assertTrue(mask.any())
            self.assertTrue((edited != im).any())
        np.testing.assert_array_equal(im, self.image[:80])

    def test_exclude_entire_border_object(self):
        m = np.eye(10, dtype=bool)
        m[2:4, 6:8] = True
        self.assertEqual(lattice.area_map(m).max(), 10)
        areas = lattice.area_map(m, 2)
        self.assertEqual(areas.sum(), 16)
        self.assertEqual(areas[2, 6], 4)

    @patch.object(lattice, "response")
    def test_preserve_prior_and_apply_limits(self, response):
        familiar = np.zeros((64, 64), bool)
        familiar[10:13, 10:13] = True
        model = lattice.Lattice([], None, None, familiar, 4, 4, 3)
        prior = np.ones((128, 128), bool)
        self.assertIs(model.options(self.image, prior)["joint"], prior)
        response.assert_not_called()
        z = familiar.copy()
        z[:4, :4] = True
        z[20:22, 20:22] = True
        z[30:33, 30:33] = True
        response.return_value = z
        out = model.options(self.image, ~prior)
        self.assertTrue(out["raw"][22, 22])
        self.assertTrue(out["unrestricted"][2, 2])
        self.assertFalse(out["joint"][:50].any())
        self.assertTrue(out["joint"][62, 62])
