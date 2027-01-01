import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_rhythm import Rhythm, clusters, spectrum


class RhythmTest(unittest.TestCase):
    def setUp(self):
        self.depth = np.full((128, 128), 80.0)
        x = np.arange(128)
        self.image = np.broadcast_to(
            (128 + 90 * np.cos(2 * np.pi * x * 6 / 32))[None, :, None], (128, 128, 3)
        ).astype("B")
        self.empty = np.zeros_like(self.depth, dtype=bool)

    def test_spacing_and_rotation(self):
        for im in [self.image, self.image.transpose(1, 0, 2).copy()]:
            field = spectrum(im)
            np.testing.assert_array_equal(field[:, :, 0], 6)
            self.assertTrue(np.all(field[:, :, 2] > 0.105))

    def test_constant_region_is_quiet(self):
        field = spectrum(np.zeros_like(self.image))
        self.assertTrue(np.isfinite(field).all())
        self.assertFalse(list(clusters(field, self.depth, 16)))

    def test_opposite_directions_are_equivalent(self):
        field = np.zeros((4, 4, 4))
        field[1, :, :] = [6, 0, 0.2, 6]
        field[1, ::2, 1] = np.pi
        (row,) = clusters(field, self.depth, 16)
        self.assertAlmostEqual(row.score, 0.8)
        self.assertAlmostEqual(np.ptp(row.offsets), 24)

    def test_healthy_limit_and_existing_mask(self):
        layer = SimpleNamespace(depth=self.depth, width=16)
        model = Rhythm.learn(layer, [self.image], [self.image])
        self.assertIs(model.options(self.image, self.empty)["complete"], self.empty)
        model.limits[:] = 0.4
        self.assertTrue(model.options(self.image, self.empty)["complete"].any())
        self.empty[5, 5] = True
        self.assertIs(model.options(self.image, self.empty)["complete"], self.empty)

    def test_ignore_unavailable_and_empty_geometry(self):
        self.assertIsNone(Rhythm.learn(None, [self.image], [self.image]))
        layer = SimpleNamespace(depth=self.depth * 0, width=16)
        self.assertIsNone(Rhythm.learn(layer, [self.image], [self.image]))

    def test_reject_crosswise_cluster(self):
        field = np.zeros((4, 4, 4))
        field[:, 1, :] = [6, 0, 0.2, 6]
        self.assertFalse(list(clusters(field, self.depth, 16)))
