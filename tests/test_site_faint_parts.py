import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_faint_parts as faint


class FaintPartsTest(unittest.TestCase):
    def setUp(self):
        self.image = np.full((96, 96, 3), 60, "B")
        self.core = np.ones((24, 24), bool)
        self.model = faint.Model(None, self.core, 800, 110, 1)
        self.z = np.full(self.core.shape, -4, "f")
        self.z[7:15, 6:13] = 4

    def test_support_declines_blank_collection(self):
        self.assertIsNone(faint.fit([self.image], [self.image]))
        self.assertIsNone(faint.fit([], []))

    def test_peak_respects_learned_region(self):
        self.core[:] = False
        self.core[10, 9] = True
        self.z[:4, :4] = 100
        value, x, y = faint.peak(self.z, self.core)
        self.assertEqual((x, y), (9, 10))
        self.assertEqual(value, 4)

    def test_component_excludes_separate_patch(self):
        self.z[20:, 20:] = 6
        mask = faint.component(self.z, 9, 10, (96, 96), 0)
        self.assertTrue(mask[42, 40])
        self.assertFalse(mask[90, 90])
        self.assertIsNone(faint.component(self.z, 0, 0, (96, 96), 0))

    def test_protect_prior_and_reject_bright_material(self):
        with patch.object(faint, "score", return_value=self.z):
            self.assertIsNotNone(faint.propose(self.model, self.image, 0))
            self.assertIsNone(faint.propose(self.model, self.image, 80))
            self.assertIsNone(faint.propose(self.model, self.image, 1700))
            self.assertIsNone(faint.propose(self.model, self.image + 100, 0))

    def test_training_is_repeatable_and_keeps_half_intact(self):
        pieces = np.full((3, 64, 128), 180, "B")
        pattern = np.ones((64, 128), "B")
        data = faint.examples(
            [self.image], pieces, pattern, np.array([[48, 48]]), 7, n=8
        )
        self.assertFalse(data[1][::2].any())
        self.assertTrue(data[1][1::2].any())
        state = torch.get_rng_state()
        first = faint.train(data, 7, steps=2)
        second = faint.train(data, 7, steps=2)
        torch.testing.assert_close(torch.get_rng_state(), state)
        np.testing.assert_array_equal(
            faint.score(first, self.image), faint.score(second, self.image)
        )
