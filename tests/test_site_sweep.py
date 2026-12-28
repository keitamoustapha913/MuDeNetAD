import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_sweep import (
    Sweep,
    bend,
    consensus,
    outline,
    reference,
    scores,
    tilt,
    train,
)


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.patch = np.full((48, 48), 25, dtype="f")
        self.patch[23:26, 8:40] = 130
        self.bank = np.stack([self.patch] * 4)

    def test_simulation_and_training(self):
        image = bend(self.patch, np.random.default_rng(42))
        self.assertEqual(image.shape, (16, 32))
        self.assertTrue(np.any(image != self.patch[16:32, 8:40]))
        state = torch.get_rng_state()
        net = train((self.bank, self.bank), 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(np.isfinite(scores(net, self.bank)).all())

    def test_both_directions(self):
        with patch(
            "normal_parts.site_sweep.score",
            side_effect=[np.array([3, 5]), np.array([4, 1])],
        ):
            np.testing.assert_array_equal(scores(None, self.bank[:2]), [3, 1])

    def test_outline_moves_with_reference(self):
        ref = reference(np.roll(self.bank, 2, axis=1))
        mask = outline(self.patch, ref)
        self.assertTrue(mask[24:27, 10:38].all())
        self.assertFalse(mask[:22].any())
        self.assertFalse(mask[:, 40:].any())

    def test_keep_existing_warning(self):
        old = np.eye(10, dtype=bool)
        model = Sweep((), None, (), 0)
        self.assertIs(model.refine(None, old), old)

    def test_missing_views(self):
        with patch("normal_parts.site_sweep.views", return_value=([], [])):
            self.assertFalse(Sweep((), None, (), 0).predict(self.patch).any())

    def test_require_strict_improvement_over_healthy_limit(self):
        ref = reference(self.bank)
        model = Sweep((), None, ref, 3.0)
        views = ([self.patch], [np.eye(2, 3)])
        with (
            patch("normal_parts.site_sweep.views", return_value=views),
            patch(
                "normal_parts.site_sweep.consensus",
                side_effect=[np.array([3.0]), np.array([3.1])],
            ),
        ):
            self.assertFalse(model.predict(self.patch).any())
            self.assertTrue(model.predict(self.patch).any())

    def test_tilt_keeps_a_straight_axis(self):
        image = tilt(self.patch, np.random.default_rng(42))
        axis = np.average(
            np.arange(16)[:, None] * np.ones_like(image), axis=0, weights=image - 25
        )
        self.assertGreater(abs(axis[-1] - axis[0]), 1)
        np.testing.assert_allclose(
            axis, np.linspace(axis[0], axis[-1], len(axis)), atol=0.04
        )

    def test_average_after_reflection(self):
        with patch(
            "normal_parts.site_sweep.scores",
            side_effect=[np.array([3, 5]), np.array([4, 1])],
        ):
            np.testing.assert_array_equal(
                consensus((None, None), self.bank[:2]), [3.5, 3]
            )
