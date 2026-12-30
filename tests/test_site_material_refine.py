import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_material_refine as review


class MaterialRefinementTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((60, 80), bool)
        self.mask[20:40, 30:50] = True

    def test_only_new_material_survives(self):
        m = self.mask
        updates = [
            (m, m, m),
            (None, None, None),
            (None, None, ~m & False),
            (None, None, m),
        ]
        captured = {}
        self.assertEqual(list(review.capture(iter(updates), captured)), updates)
        self.assertEqual(list(captured), [3])
        self.assertIs(captured[3], m)
        with patch.object(review, "load_normals") as load:
            self.assertEqual(
                list(review.inspect(None, [], [0] * 4, captured, None, 42)), []
            )
            load.assert_not_called()

    def test_outward_growth_is_local_and_weak_edges_can_recede(self):
        z = np.zeros(self.mask.shape, "f")
        z[20:40, 35:54] = 3
        z[:10] = 30
        refined = review.trace(z, self.mask, 24)
        self.assertTrue(refined[30, 51])
        self.assertFalse(refined[30, 30])
        self.assertFalse(refined[:10].any())
        self.assertIsNone(review.trace(z * 0, self.mask, 24))

    def test_flat_inputs_are_finite_and_training_preserves_random_state(self):
        image = np.full((31, 45, 3), 80, "B")
        roi = np.ones((16, 23), bool)
        self.assertIsNone(review.fit([image], ~roi, 7))
        before = torch.random.get_rng_state()
        model = review.fit([image], roi, 7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        for field in review.scores(image, model):
            self.assertEqual(field.shape, image.shape[:2])
            self.assertTrue(np.isfinite(field).all())

    def test_follow_requires_connected_change_in_same_direction(self):
        field = np.zeros((*self.mask.shape, 2), "f")
        field[20:40, 30:70, 0] = 4
        field[20:40, 20:30, 0] = -4
        field[10:13, 30:50, 0] = 4
        mask = review.follow(field, self.mask, 24)
        self.assertTrue(mask[30, 55])
        self.assertFalse(mask[30, 65])
        self.assertFalse(mask[30, 25])
        self.assertFalse(mask[11, 40])

    def test_opposing_colors_leave_insufficient_evidence(self):
        field = np.zeros((*self.mask.shape, 2), "f")
        field[:, :40] = -1
        field[:, 40:] = 1
        self.assertIsNone(review.follow(field, self.mask, 24))
        self.assertIsNone(review.follow(field, self.mask & False, 24))

    def test_strong_shift_limits_subtraction(self):
        raw = np.full((*self.mask.shape, 2), 5, "f")
        np.testing.assert_allclose(review.scaled(raw, raw - 1, self.mask), 4.75)
        np.testing.assert_allclose(review.scaled(raw, raw - 4, self.mask), 1)
