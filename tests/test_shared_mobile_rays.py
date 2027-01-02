import unittest

import numpy as np
import torch

from normal_parts.shared_mobile_rays import coverage, extents, grid, sample, train


class RayTests(unittest.TestCase):
    def setUp(self):
        self.coords, self.d = grid(13, 83)
        self.sizes = np.array([57, 83])

    def infer(self, profiles, margin=0.2):
        return extents(profiles, self.d, self.sizes, 13, margin)

    def profiles(self, lengths):
        return (self.d[None, :] <= np.array(lengths)[:, None] - 6).astype("f")

    def test_grid_direction_and_channel_order(self):
        im = np.zeros((100, 100), "B")
        im[20, 40] = 100
        im[40, 20] = 200
        samples = sample(im, np.array([[20, 20]]), self.coords)
        self.assertEqual(samples[0, 0, 4, 10], 100)
        self.assertEqual(samples[0, 30, 4, 10], 200)

    def test_reject_backwards_and_lateral_rays(self):
        delta = torch.tensor([[0.0], [np.pi], [np.pi / 2]])
        result = coverage(torch.tensor([0, 20, 60]), delta, torch.full((3, 1), 57), 13)
        self.assertEqual(
            result.tolist(), [[False, True, False], [False] * 3, [False] * 3]
        )

    def test_valid_pair_either_order(self):
        for pair in [[57, 83], [83, 57]]:
            self.assertIsNone(self.infer(self.profiles(pair)))

    def test_repeated_length(self):
        for length in self.sizes:
            pair = [length] * 2
            np.testing.assert_array_equal(self.infer(self.profiles(pair)), pair)

    def test_short_tip_estimated_from_occupied_prefix(self):
        for length in [36, 40, 44]:
            pair = [83, length]
            np.testing.assert_array_equal(self.infer(self.profiles(pair)), pair)

    def test_weak_signal_and_uncertain_extension(self):
        self.assertIsNone(self.infer(self.profiles([0, 0])))
        scores = self.profiles([57, 83])
        scores[0, self.d > 52] = 0.6
        self.assertIsNone(self.infer(scores))
        np.testing.assert_array_equal(self.infer(scores, 0), [83, 83])

    def test_local_rng_and_deterministic_training(self):
        x = np.zeros((2, 120, 9, len(self.d)), "B")
        labels = np.array([[359, 57], [90, 83]])
        before = torch.get_rng_state()
        a = train(x, labels, self.d, 13, 7, steps=2)
        b = train(x, labels, self.d, 13, 7, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(p, q)
