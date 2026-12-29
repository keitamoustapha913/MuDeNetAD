import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_layout_vote as layout


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[20.0, 20.0], [60.0, 60.0], [90.0, 90.0]])
        self.bank = np.repeat(self.points[None], 10, axis=0)

    def test_assignment_ignores_detection_order(self):
        distance, errors = layout.residuals(self.bank, self.points[::-1])
        self.assertEqual(distance, 0)
        self.assertFalse(errors.any())

    def test_displaced_member_and_duplicate_cannot_share_a_match(self):
        moved = self.points.copy()
        moved[1] += np.array([5, 12])
        distance, errors = layout.residuals(self.bank, moved)
        self.assertEqual(distance, 13)
        self.assertEqual(errors[:, 0].argmax(), 1)
        moved[1] = moved[0]
        self.assertGreater(layout.residuals(self.bank, moved)[0], 0)

    def test_unqualified_counts_and_locations(self):
        pool = SimpleNamespace(limit=1, part=np.ones((100, 100), bool))
        rows = np.column_stack([self.points, np.full(3, 2)])
        np.testing.assert_array_equal(layout.valid(rows, pool, 3), self.points)
        self.assertIsNone(layout.valid(rows, pool, 2))
        pool.part[20, 20] = False
        self.assertIsNone(layout.valid(rows, pool, 3))

    def test_fit_retains_random_state_and_simulation_keeps_layouts(self):
        state = torch.get_rng_state()
        original = self.bank.copy()
        layout.fit(self.bank, 20, 7)
        np.testing.assert_array_equal(original, self.bank)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_boundary_can_move_and_grow(self):
        im = np.zeros((160, 160, 3), "B")
        cv.circle(im, (73, 81), 42, (80, 110, 160), -1)
        circle = layout.boundary(im, np.array([78, 76]), 32)
        np.testing.assert_allclose(circle, [73, 81, 42], atol=2)
        out = layout.disk(im.shape[:2], circle)
        self.assertTrue(out[81, 73])
        self.assertFalse(out[81, 120])

    def test_healthy_match_keeps_prior(self):
        self.assertEqual(
            layout.proposals(None, self.points, self.bank, 0, 20, None), {}
        )
