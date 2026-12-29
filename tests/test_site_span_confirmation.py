import unittest

import numpy as np
import torch

from normal_parts import site_span_confirmation as confirm


class ConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.sizes = [80, 120]
        self.rows = np.array(
            [
                [size, 10, 0, 0, 0, level]
                for size in self.sizes
                for level in range(80, 188, 12)
            ]
        )

    def test_duplicates_at_same_level_do_not_increase_evidence(self):
        profile = confirm.profiles(self.rows, self.sizes)
        np.testing.assert_array_equal(
            profile, confirm.profiles(np.repeat(self.rows, 4, axis=0), self.sizes)
        )
        self.assertEqual(profile.shape, (2, 18))
        self.assertFalse(confirm.profiles(self.rows[:0], self.sizes).any())

    def test_learned_verifier_requires_both_lengths(self):
        state = torch.get_rng_state()
        net = confirm.fit([self.rows] * 40, self.sizes, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(confirm.confidence(net, self.rows, self.sizes), 0.9)
        self.assertLess(
            confirm.confidence(net, self.rows[self.rows[:, 0] == 80], self.sizes), 0.1
        )

    def test_retain_duplicate_and_extra_part(self):
        def uncertain(lengths, third):
            return confirm.uncertain(
                (np.array([4, 3, third]), np.array(lengths), None),
                (np.array(self.sizes), 5, 2),
            )

        self.assertFalse(uncertain([82, 81], 1))
        self.assertFalse(uncertain([80, 97], 3))
        self.assertTrue(uncertain([80, 97], 1))

    def test_no_inventory_keeps_every_prior(self):
        rows = [(True, False, 4, 0, 0)]
        result = confirm.extend(None, {42: {"calibrated": rows}}, {}, {}, None)
        for key in confirm.METHODS:
            self.assertEqual(result[42][key], rows)
            self.assertIsNot(result[42][key], rows)
