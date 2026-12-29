import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_interior_memory as memory
from normal_parts import site_material_interleaving as mix


class MaterialInterleavingTests(unittest.TestCase):
    def setUp(self):
        _, x = np.indices((32, 48))
        self.cell = (x >= 8) & (x < 40)
        self.parts = np.stack([self.cell & (x < 24), self.cell & (x >= 24)])
        self.clean = np.stack([*self.parts, ~self.cell], axis=2).astype("f")

    def reviewed(self, test, flags):
        with patch.object(mix, "classify", return_value=(self.clean[None], test[None])):
            return mix.review(
                None, [self.cell], self.parts, np.array([flags], bool), 42
            )

    def test_interleaving_requires_prior_warning(self):
        test = self.clean.copy()
        test[self.cell] = [0.5, 0.5, 0]
        self.assertEqual(self.reviewed(test, [False, False]), {})
        np.testing.assert_array_equal(self.reviewed(test, [True, False])[0], self.cell)

    def test_partial_exposure_and_complete_loss_differ(self):
        test = self.clean.copy()
        test[:6, self.cell[0]] = [0, 0, 1]
        mask = self.reviewed(test, [True, True])[0]
        np.testing.assert_array_equal(mask, test[..., 2].astype(bool) & self.cell)
        test[self.cell] = [0, 0, 1]
        self.assertEqual(self.reviewed(test, [True, True]), {})

    def test_intrusion_is_confined_to_affected_region(self):
        test = self.clean.copy()
        test[:, 16:24] = [0, 1, 0]
        mask = self.reviewed(test, [True, False])[0]
        self.assertTrue(mask[:, 19].all())
        self.assertFalse(mask[~self.parts[0]].any())

    def test_training_preserves_rng_and_declines_small_cores(self):
        data = [np.stack([self.clean] * 4)] * 3
        state = torch.get_rng_state()
        val, test = mix.classify(data, self.parts, 42, steps=2)
        np.testing.assert_array_equal(val, test)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertIsNone(mix.classify(data, self.parts[:, :, :2], 42, steps=2))

    def test_peak_support_and_absence(self):
        image = np.full((64, 96, 3), 245, "B")
        for center in [(25, 32), (70, 32)]:
            cv.circle(image, center, 12, (0, 65, 215), -1)
        cell = np.ones(image.shape[:2], bool)
        points = memory.centers(image, cell, 2, 12)
        np.testing.assert_allclose(sorted(p[0] for p in points), [25, 70], atol=2)
        self.assertIsNone(memory.centers(image, ~cell, 2, 12))

    def test_connected_excess_beats_isolated_peak(self):
        field = np.zeros((20, 20), "f")
        self.assertEqual(memory.strongest(field), (0, None))
        field[0, 0] = 4
        field[5:10, 5:10] = 1
        score, mask = memory.strongest(field)
        self.assertAlmostEqual(score, 5, places=5)
        np.testing.assert_array_equal(mask, field == 1)

    def test_dominant_material_preserves_its_own_region(self):
        test = self.clean.copy()
        test[self.cell] = [0.92, 0.08, 0]
        self.assertEqual(self.reviewed(test, [True, True]), {})
        with patch.object(mix, "classify", return_value=(self.clean[None], test[None])):
            changes = mix.review(
                None, [self.cell], self.parts, np.ones((1, 2), bool), 42, dominance=True
            )
        np.testing.assert_array_equal(changes[0], self.parts[1])
