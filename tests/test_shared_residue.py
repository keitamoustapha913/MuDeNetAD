import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_residue as residue


class ResidueTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((240, 320, 3), "B")
        self.rows = [
            (n, 32, np.array([40.0, y]), np.array([1.0, 0.0]))
            for n, y in [(100, 60), (160, 160)]
        ]
        self.model = SimpleNamespace(
            width=32,
            lengths=[100, 160],
            sizes=[100, 160],
            matches=lambda gray, parts: (None, [(0.9, 0, 0), (0.8, 0, 0)]),
        )
        self.depth = np.full((240, 320), 80.0)
        self.grid = residue.sampling_grid(self.model)
        self.x = residue.channels(self.image)

    def test_constant_surface_has_no_texture(self):
        self.assertEqual(self.x.shape, (3, 60, 80))
        self.assertFalse(self.x[1:].any())

    def test_dense_targets_require_one_reliable_pair(self):
        y = residue.targets(self.image, self.rows, self.model)
        self.assertEqual(y[15, 14], 1)
        self.assertEqual(y[15, 25], 2)
        self.assertEqual(y[15, 44], 0)
        self.assertEqual(y[40, 44], 2)
        self.assertIsNone(residue.targets(self.image, self.rows[:1], self.model))
        self.model.matches = lambda gray, parts: (None, [(0.1, 0, 0), (0.8, 0, 0)])
        self.assertIsNone(residue.targets(self.image, self.rows, self.model))

    def test_fits_two_distinct_heads_and_orients_shafts(self):
        y = residue.targets(self.image, self.rows, self.model)
        p = np.eye(3, dtype="f")[y].transpose(2, 0, 1)
        a, b = residue.fit_pair(p, self.grid, self.x)
        self.assertLess(a[0][1], b[0][1])
        for _, axes, _, _ in [a, b]:
            self.assertGreater(axes[0, 0], 0.95)
        p[1, 30:] = 0
        self.assertEqual(residue.fit_pair(p, self.grid, self.x), [])

    def test_texture_discount_follows_learned_band(self):
        field = np.zeros((2, 2, 4))
        field[:, :, 0] = 5
        field[:, :, 2] = 0.2
        xy = np.array([[0, 0], [4, 2], [9, 9], [40, 40]])
        np.testing.assert_array_equal(residue.evidence((25, xy), field, 5), [10, 0])
        np.testing.assert_array_equal(residue.evidence((25, xy), field, 8), [10, 10])

    def test_hull_fills_gaps_only_above_calibration(self):
        model = residue.Residue(
            self.model, self.depth, self.grid, None, 7, 10, np.array([8.0, 6.0])
        )
        prior = np.zeros(self.depth.shape, bool)
        corners = np.array([[10, 10], [20, 10], [20, 20], [10, 20]])
        with patch.object(
            model, "inspect", return_value=(np.array([8, 7]), corners)
        ) as check:
            opts = model.options(self.image, prior)
            self.assertFalse(opts["energy"].any())
            self.assertEqual(opts["texture"].sum(), 4)
            self.assertTrue(opts["complete"][15, 15])
            self.assertFalse(prior.any())
            prior[0, 0] = True
            self.assertIs(model.options(self.image, prior)["complete"], prior)
            check.assert_called_once()

    def test_rejects_unsupported_and_weak_fits(self):
        self.assertIsNone(residue.Residue.learn(None, None, [], [], 42))
        self.assertIsNone(
            residue.Residue.learn(
                self.model, self.depth[:33], [self.image], [self.image], 42
            )
        )
        self.assertEqual(
            residue.remaining(self.image, [], [], self.model, self.depth), []
        )
        self.assertEqual(
            residue.remaining(
                self.image, [(None, None, 0.3, 0.8)], [], self.model, self.depth
            ),
            [],
        )

    def test_training_is_repeatable_and_preserves_rng(self):
        x = np.ones((3, 8, 8), "f")
        y = np.zeros((8, 8), "B")
        y[2:4] = 1
        y[4:] = 2
        state = torch.get_rng_state()
        a, b = [residue.predict_maps(residue.train([x], [y], 7), [x]) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)
