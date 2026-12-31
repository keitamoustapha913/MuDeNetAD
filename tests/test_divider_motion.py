import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from composition_review import CompositionReview
from divider_motion import DividerReview, centers, fit_linear, fit_mixture, strips
from divider_motion_check import held_error


class MotionTests(unittest.TestCase):
    def setUp(self):
        x = np.arange(33, dtype="f")
        shifts = np.tile(np.arange(-4, 5, dtype="f"), 4)[:, None, None, None]
        data = np.exp(-(((x - 16 - shifts) / 3) ** 2))
        self.training = np.tile(data, (1, 4, 4, 1))
        self.weak = np.array([True, False, True, False])

    def test_strips_in_grid_order(self):
        axes = [np.array([10, 60, 110]), np.array([10, 50, 90])]
        self.assertEqual(
            list(strips(axes)),
            [
                (0, slice(20, 100), slice(104, 137)),
                (0, slice(100, 180), slice(104, 137)),
                (1, slice(20, 120), slice(84, 117)),
                (1, slice(120, 220), slice(84, 117)),
            ],
        )

    def test_linear_recovers_translation(self):
        predict = fit_linear(self.training)
        view = self.training[-1].copy()
        view[self.weak] = 0
        guess = predict(view, self.weak)
        self.assertTrue((centers(guess)[self.weak] > 19).all())
        np.testing.assert_array_equal(
            predict(view, np.ones(4, bool)), np.median(self.training, 0)
        )

    def test_invisible_profiles_cannot_influence_output(self):
        state = torch.get_rng_state()
        predict, weights, options = fit_mixture(self.training, self.training[:9], 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertAlmostEqual(float(weights.sum()), 1, places=5)
        self.assertTrue((weights >= 0).all())
        view = self.training[5].copy()
        result = predict(view, self.weak)
        view[self.weak] = 1e3
        np.testing.assert_array_equal(predict(view, self.weak), result)
        errors = held_error(self.training[9:18], options, weights)
        self.assertLess(errors[-2], errors[0])
        self.assertLess(errors[-2], errors[-1])

    def test_exact_gate_preserves_other_findings(self):
        image = np.zeros((80, 100, 3), np.uint8)
        mask = np.zeros(image.shape[:2], bool)
        mask[:, 48:56] = True
        decode = Mock()
        review = DividerReview([], 1, [], decode)
        with patch.object(review, "locate", return_value=(self.weak, mask)):
            for prior in (
                np.roll(mask, 1, 1),
                mask | np.eye(*mask.shape, dtype=bool),
                np.zeros_like(mask),
            ):
                self.assertIs(review.predict(image, prior), prior)
        decode.assert_not_called()

    def test_material_review_does_not_restore_replaced_strip(self):
        image = np.zeros((10, 20, 3), np.uint8)
        prior = np.zeros(image.shape[:2], bool)
        prior[:, 5] = True
        moved = np.roll(prior, 2, axis=1)
        extra = np.roll(prior, 7, axis=1)
        shift, absence, divider = Mock(), Mock(), Mock()
        shift.predict.return_value = prior | extra
        absence.predict.return_value = prior
        divider.predict.return_value = moved
        result = CompositionReview(shift, absence, divider).predict(image, prior)
        np.testing.assert_array_equal(result, moved | extra)
        for model in (shift, absence, divider):
            self.assertIs(model.predict.call_args.args[1], prior)

    def test_flat_input_has_no_layout(self):
        frames = np.zeros((10, 80, 100, 3), np.uint8)
        self.assertIsNone(DividerReview.fit(frames, frames, 42))
