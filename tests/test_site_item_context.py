import unittest

import numpy as np
import torch

from normal_parts import site_item_context as context
from normal_parts import site_item_density as density


class ItemContextTest(unittest.TestCase):
    def test_radius_ignores_rotation_while_xy_tracks_orientation(self):
        radial = context.locations("radius")
        xy = context.locations("xy")
        torch.testing.assert_close(radial, torch.rot90(radial, 1, (0, 1)))
        torch.testing.assert_close(xy[..., 2:], radial)
        self.assertFalse(torch.equal(xy, torch.rot90(xy, 1, (0, 1))))

    def test_conditioned_density_is_reproducible_and_keeps_rng_state(self):
        bank = np.random.default_rng(42).standard_normal(
            (2, 2, density.SUPPORT.sum(), 18)
        ).astype("f")
        state = torch.random.get_rng_state()
        a = context.predict(bank, bank[:1], 7, "radius", steps=2)
        b = context.predict(bank, bank[:1], 7, "radius", steps=2)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(a.any())
        self.assertFalse(a[:, :, ~density.INTERIOR].any())
        torch.testing.assert_close(state, torch.random.get_rng_state())

    def test_conditioning_changes_density_at_fixed_appearance(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            model = density.Flow(1)
            x = torch.zeros((2, 18))
            scores = model(x, torch.tensor([[0.0], [1.0]]))
            self.assertNotEqual(scores[0].item(), scores[1].item())

    def test_vote_requires_two_peaks_at_the_same_position(self):
        scores = [
            np.array([[1, 0], [1.2, 0], [1.2, 0]]),
            np.array([[0, 4], [0, 5], [5, 0]]),
            np.array([[2, 0], [2, 1], [1, 0]]),
        ]
        voted = context.consensus(scores, 1)
        self.assertFalse((voted[0] > 1).any())
        self.assertTrue(voted[1, 0] > 1)
        scores[0][1] = 100
        np.testing.assert_array_equal(context.consensus(scores, 1)[1], voted[1])

    def test_occupied_and_subthreshold_predictions_are_untouched(self):
        scores = [np.array([[[[2.0]]], [[[1.0]]]])]
        occupied = np.array([[True], [False]])
        self.assertEqual(context.outline(None, None, None, 1, (5, 5), scores, occupied), {})

    def test_samples_can_use_every_candidate_when_no_spare_exists(self):
        image = np.full((100, 120, 3), 110, "B")
        points = np.array([[35, 45, 1], [80, 55, 1]])
        patches = density.samples(image, points, 24, spare=False)
        self.assertEqual(patches.shape, (2, density.SUPPORT.sum(), 18))

    def test_zero_control_has_identical_input_width(self):
        zeros = context.locations("zero")
        self.assertEqual(zeros.shape, context.locations("xy").shape)
        self.assertFalse(zeros.any())

    def test_does_not_vote_with_an_even_number_of_models(self):
        with self.assertRaises(ValueError):
            context.review([[], [], []], None, np.ones((0, 2), bool), starts=2)
