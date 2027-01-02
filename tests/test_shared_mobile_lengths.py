import unittest

import numpy as np
import torch

from normal_parts.shared_mobile_lengths import (
    Pairs,
    direction,
    encode,
    ends,
    extract,
    lengths,
    train,
)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.sizes = np.array([20, 36])
        self.pair = np.array(
            [[20, 6, 95, 40, 20, 0], [36, 6, 160, 40, 60, 0]], dtype=float
        )

    def mask(self, flip=(False, False)):
        return ends((85, 90), self.pair, flip, self.sizes, 5)

    def test_require_cooccurrence(self):
        a, b = self.pair
        self.assertIsNone(lengths([], 5))
        self.assertIsNone(lengths([[a], [b], [a, b]], 5))
        self.assertIsNone(lengths([[a], [a]], 5))
        np.testing.assert_array_equal(lengths([[a, b], [a, b], [a]], 5), self.sizes)

    def test_normal_pair(self):
        self.assertFalse(self.mask().any())

    def test_two_shorter_matches_mark_missing_ends(self):
        self.pair[1, 0] = 20
        mask = self.mask((False, True))
        self.assertTrue(mask[20, 58] and mask[60, 22])
        self.assertFalse(mask[20, 40] or mask[60, 58])

    def test_two_long_matches_mark_surplus_ends(self):
        self.pair[0, 0] = 36
        self.pair[1, 5] = 90
        mask = self.mask()
        self.assertTrue(mask[20, 50] and mask[70, 40])
        self.assertFalse(mask[20, 40] or mask[60, 40])

    def test_one_unusually_short_item_uses_other_as_reference(self):
        self.pair[0, 0] = 10
        mask = self.mask()
        self.assertFalse(mask[60].any())
        self.assertTrue(mask[20, 50])
        self.assertFalse(mask[20, 58])

    def test_flip_alignment(self):
        im = np.zeros((85, 90), "B")
        im[17:24, 30:34] = 255
        sample = extract(im, self.pair[0])
        crops = np.stack([sample, sample[:, ::-1]])
        x, flip = encode(crops, direction(crops))
        self.assertNotEqual(flip[0], flip[1])
        torch.testing.assert_close(x[0], x[1])

    def test_training_is_repeatable_and_keeps_rng(self):
        x = torch.zeros((3, 12, 32))
        dist = np.array([0, 5, 20])
        before = torch.get_rng_state()
        a = train(x, dist, 10, 7, steps=3)
        b = train(x, dist, 10, 7, steps=3)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        torch.testing.assert_close(a(x), b(x))

    def test_abstain_without_negative_examples(self):
        images = [np.zeros((85, 90), "B")] * 2
        self.assertIsNone(Pairs.learn(images, [self.pair] * 2, 5, 42))
