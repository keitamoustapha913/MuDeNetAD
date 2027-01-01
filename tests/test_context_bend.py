import unittest

import torch

from context_bend import bend, learn, scores


class BendTest(unittest.TestCase):
    def test_partial(self):
        x = torch.zeros(2, 17, 8)
        x[:, 8] = 1
        z = bend(x, torch.tensor([0.0, 0.9]), torch.tensor([3, 3]))
        torch.testing.assert_close(x[0], z[0])
        torch.testing.assert_close(x[:, :, :3], z[:, :, :3])
        self.assertLess(float(z[1, 8, -1]), 0.01)

    def test_seed(self):
        x = torch.rand(12, 17, 8)
        state = torch.get_rng_state()
        a, b = [scores(learn(x, 7, steps=2), x) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(a.shape, (12,))
        self.assertTrue((a == b).all())

    def test_same_component_required(self):
        from unittest.mock import patch

        import numpy as np

        from context_bend import BendReview

        view = BendReview.__new__(BendReview)
        view.raw = view.high = None
        view.limits = [0.0, 0.0]
        view.region = (np.ones((8, 8), bool), slice(None), slice(None))
        view.rows = slice(None)
        view.shape = (8, 8)
        view.cutoff = 45
        cell = (0, (0, 0, 8, 8), np.eye(2, 3))
        with patch(
            "context_bend.scores",
            side_effect=[
                np.array([1, -1]),
                np.array([-1, 1]),
                np.array([1, -1]),
                np.array([1, -1]),
            ],
        ):
            tiles = torch.zeros(2, 8, 8)
            self.assertEqual(view.predict(tiles, [cell, cell]), {})
            self.assertTrue(view.predict(tiles, [cell, cell])[0].all())
