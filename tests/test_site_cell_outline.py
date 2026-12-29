import unittest

import numpy as np

from normal_parts import site_cell_outline as outline


class CellOutlineTests(unittest.TestCase):
    def setUp(self):
        self.cells = [(slice(0, 16), slice(i, i + 16)) for i in [0, 16, 32]]
        self.mask = np.zeros((16, 48), bool)

    def test_skip_missing_divider_and_empty_site(self):
        self.mask[:, 15:17] = True
        self.assertIsNone(outline.split(self.mask, self.cells, (32, 96)))
        self.mask[:, 32:] = True
        self.assertIsNone(outline.split(self.mask, self.cells, (32, 96)))
        self.mask[:, 16:] = False
        self.mask[:, :16] = True
        self.assertIsNone(outline.split(self.mask, self.cells, (32, 96)))

    def test_separate_empty_and_extra(self):
        self.mask[:, :16] = True
        self.mask[4:8, 20:24] = True
        empty, extra, prior = outline.split(self.mask, self.cells, (32, 96))
        self.assertTrue(empty[:, :32].all())
        self.assertEqual(extra.sum(), 1024)
        self.assertTrue(extra[:, 32:64].all())
        self.assertEqual(prior.sum(), 1088)

    def test_seed_does_not_activate_background(self):
        self.mask[2:4, 2:4] = True
        self.mask[7:9, 7:9] = True
        seed = np.zeros_like(self.mask)
        seed[:3, :3] = True
        selected = outline.connected(self.mask, seed)
        self.assertEqual(selected.sum(), 4)
        self.assertTrue(selected[3, 3])

    def test_normal_samples_are_repeatable(self):
        images = np.random.default_rng(42).integers(0, 256, (8, 64, 64, 3), dtype="B")
        before = images.copy()
        levels = outline.thresholds(images)
        a = outline.samples(images, levels, 42, 8)
        np.testing.assert_array_equal(a, outline.samples(images, levels, 42, 8))
        np.testing.assert_array_equal(images, before)
        self.assertEqual(a.shape, (8, 5, 48, 48))

    def test_constant_background(self):
        images = np.full((8, 64, 64, 3), 100, "B")
        self.assertFalse(outline.color(images[0], outline.thresholds(images)).any())
