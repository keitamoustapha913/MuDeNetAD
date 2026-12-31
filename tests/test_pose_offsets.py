import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import pose_offsets as po


class OffsetTests(unittest.TestCase):
    def setUp(self):
        image = np.zeros((90, 120, 3), np.uint8)
        image[30:61, 26:40] = 220
        rows = np.array([[60, 12, 60, 45, 0, i] for i in range(3)], float)
        self.data = ([image], [rows], np.array([60.0]), None, None, 12.0)

    def test_jitter_repeats_and_changes_seed(self):
        x, y = po.examples(self.data, (0,), repeats=8)
        self.assertEqual(x.shape, (8, 1, 17, 60))
        self.assertEqual(y.shape, (8, 3))
        self.assertTrue(torch.equal(y, po.examples(self.data, (0,), repeats=8)[1]))
        self.assertFalse(
            torch.equal(y, po.examples(self.data, (0,), repeats=8, seed=7)[1])
        )

    def test_missing_support_keeps_original_pose(self):
        self.assertIsNone(po.Offset.learn(self.data, (1,), [], [7]))
        self.assertIsNone(po.Offset.learn(self.data, (0,), [], [7]))
        self.data[0][0][:] = 0
        self.assertIsNone(po.examples(self.data, (0,)))

    def test_seeded_fit_leaves_rng_alone(self):
        samples = po.examples(self.data, (0,), repeats=8)
        state = torch.get_rng_state()
        a, b = [po.fit(samples, 7, steps=2) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a(samples[0]), b(samples[0])))

    def test_only_apply_mean_axial_shift(self):
        model = po.Offset(
            [
                lambda x: torch.tensor([[0.1, 1.0, 1.0]]),
                lambda x: torch.tensor([[0.3, 1.0, 1.0]]),
            ],
            10,
        )
        self.assertEqual(model.correct([]), [])
        axis = np.array([0.6, -0.8])
        origin = np.array([5.0, 6.0])
        view = np.zeros((17, 60))
        ((k, score, start, direction, image),) = model.correct(
            [(1, 0.7, origin, axis, view)]
        )
        self.assertEqual((k, score), (1, 0.7))
        np.testing.assert_allclose(start, [6.2, 4.4])
        np.testing.assert_array_equal(origin, [5.0, 6.0])
        self.assertIs(direction, axis)
        self.assertIs(image, view)

    def test_validation_requires_strict_axial_improvement(self):
        target = torch.tensor([[0.2, 0.1, 0.1]])
        self.assertFalse(po.improves(torch.tensor([[0.0, 0.1, 0.1]]), target))
        self.assertTrue(po.improves(torch.tensor([[0.1, 1.0, 1.0]]), target))
        with (
            patch.object(po.extent_sets, "proposals", return_value=self.data[1][0]),
            patch.object(po, "fit", return_value=lambda x: torch.zeros(len(x), 3)),
        ):
            self.assertIsNone(po.Offset.learn(self.data, (0,), self.data[0], [7]))
