import unittest

import numpy as np
import torch

from normal_parts import site_cell_identity as identity


class CellIdentityTest(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((65, 65), "f")
        self.body[27:38, 21:44] = 1
        self.tip = np.zeros_like(self.body)
        self.tip[31:34, 44:60] = 1
        self.model = (
            2,
            [
                (np.rot90(self.body, k).copy(), np.rot90(self.tip, k).copy())
                for k in range(4)
            ],
        )
        self.im = np.full((65, 65, 3), 20, "B")
        self.im[self.body > 0] = (180, 20, 20)
        self.im[self.tip > 0] = 210
        self.bg = np.full_like(self.im, 20)

    def test_features_do_not_depend_on_color_channel_order(self):
        a, b = identity.features([self.im, self.im[:, :, ::-1]])
        torch.testing.assert_close(a, b)
        self.assertEqual(a.shape, (1, 32, 66))

    def test_fit_is_repeatable_and_restores_rng(self):
        state = torch.random.get_rng_state()

        def infer():
            return identity.fit([self.im], 7, steps=3)(identity.features([self.im]))

        torch.testing.assert_close(infer(), infer())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_rotation_and_network_decision(self):
        for k in range(4):
            im = np.rot90(self.im, k).copy()
            mask = np.rot90(self.body, k) > 0
            tip = np.rot90(self.tip, k) > 0
            args = im, mask, np.zeros_like(mask, "B"), self.bg, self.model

            def net(x):
                return torch.tensor(0.0)

            self.assertIs(identity.complete(*args, (net, 1)), mask)
            result = identity.complete(*args, (net, -1))
            self.assertTrue(result[tip].all())
            self.assertTrue(result[mask].all())
            _, patch = identity.match(*args)
            np.testing.assert_array_equal(patch, self.im)

    def test_insufficient_evidence_keeps_previous_behavior(self):
        empty = self.body < 0
        self.assertIsNone(identity.train_review([], [], None, 0, self.model, 7))
        self.assertIs(identity.complete(self.im, empty, None, None, None, None), empty)
