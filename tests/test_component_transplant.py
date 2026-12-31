import unittest

import cv2 as cv
import numpy as np
import torch

from component_transplant import cutouts, fields, fit, insert, outline, peak


class TransferTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((80, 80, 3), "B")
        for x in (10, 45):
            cv.rectangle(image, (x, 10), (x + 18, 40), (20, 110, 220), -1)
        self.bank = cutouts([image])
        self.tiles = np.full((4, 72, 80, 3), 80, "B")
        self.labels = np.ones((72, 80), "B")

    def test_components_and_soft_mask(self):
        self.assertEqual(len(self.bank), 2)
        self.assertEqual(cutouts([self.tiles[0]]), [])
        before = self.tiles[0, :48, :48]
        edited, alpha = insert(before, self.bank[0], np.random.default_rng(42))
        self.assertGreater(alpha.sum(), 0)
        self.assertTrue(np.all((alpha >= 0) & (alpha <= 1)))
        np.testing.assert_array_equal(edited[:4], before[:4])
        self.assertTrue((before == 80).all())

    def test_seed_and_dimensions(self):
        state = torch.get_rng_state()

        def run():
            model = fit(self.tiles, self.labels, self.bank, 7, steps=2)
            return fields(model, self.tiles)

        first = run()
        self.assertEqual(first.shape, (4, 36, 40))
        np.testing.assert_array_equal(first, run())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_peak_and_connectivity(self):
        f = np.full((36, 40), -1.0, "f")
        f[5:10, 5:10] = 10
        f[20:25, 30:35] = 5
        self.labels[:30] = 0
        score, point = peak(f, self.labels)
        self.assertEqual(score, 5)
        mask = outline(f, point, (72, 80))
        self.assertTrue(mask[44, 64])
        self.assertFalse(mask[14, 14])
        self.assertFalse(outline(f, (0, 0), mask.shape).any())

    def test_requires_an_observed_source_and_destination(self):
        with self.assertRaises(ValueError):
            fit(self.tiles, self.labels, [], 42)
        with self.assertRaises(ValueError):
            fit(self.tiles, np.zeros_like(self.labels), self.bank, 42)
