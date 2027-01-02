import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import shared_dense_axis as axis


class AxisTests(unittest.TestCase):
    def setUp(self):
        self.parts = np.array(
            [[4, 2, 1, 25, 40, 5, 14], [3, 2, 1, 30, 85, 180, 14]], float
        )
        self.sizes = np.array([57, 83])

    def test_profile_recovers_horizontal_shaft(self):
        image = np.zeros((120, 120), np.uint8)
        cv.rectangle(image, (25, 35), (100, 45), 200, -1)
        profile = image[26:55, 45].astype(float)
        updated = axis.refine(image, self.parts[0], 50, profile, 2)
        self.assertAlmostEqual(updated[5], 0, delta=0.5)
        self.assertEqual(self.parts[0, 5], 5)
        np.testing.assert_array_equal(
            axis.refine(image, self.parts[0], 10, profile), self.parts[0]
        )

    def test_agreement_is_per_part_and_strict(self):
        a, b = self.parts.copy(), self.parts.copy()
        a[:, 5] += 3
        b[:, 5] += [1, 9]
        out = axis.blend(self.parts, a, b)
        self.assertEqual(out[0, 5], 7)
        np.testing.assert_array_equal(out[1], self.parts[1])

    def test_companion_and_early_ranges(self):
        pairs = list(
            axis.candidates(self.parts, [0, 180], np.array([34, 64]), self.sizes, 14)
        )
        self.assertEqual(pairs[0][1], [(50, 76), (50, 76)])
        self.assertEqual(pairs[1][1], [(34, 76), None])
        self.parts[1, 2] = -1
        pairs = list(
            axis.candidates(self.parts, [0, 180], np.array([34, 64]), self.sizes, 14)
        )
        self.assertEqual(pairs[0][1], [(34, 50), None])
        self.assertFalse(
            list(
                axis.candidates(
                    self.parts, [0, 180], np.array([50, 76]), self.sizes, 14
                )
            )
        )

    def test_ranker_is_reproducible_without_changing_random_state(self):
        fields = np.random.default_rng(42).integers(256, size=(3, 2, 29, 20))
        state = torch.get_rng_state()
        a = axis.train(fields, 7, steps=2)
        b = axis.train(fields, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_no_replacement_for_partial_match(self):
        from unittest.mock import patch

        mask = axis.draw(self.parts, [(50, 76)] * 2, (440, 640), 14)
        mask[0, 0] = True
        with patch.object(axis, "train"), patch.object(axis, "refine") as refine:
            outputs = axis.review(
                np.zeros((2, 220, 320), np.uint8),
                np.tile([5, 180], (2, 1)),
                np.stack([self.parts] * 2),
                np.tile([50, 76], (2, 1)),
                self.sizes,
                14,
                1,
                1,
                [mask],
                7,
            )
        refine.assert_not_called()
        for result in outputs.values():
            self.assertIs(result[0], mask)
