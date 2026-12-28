import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_assortment import Assortment


class AssortmentTests(unittest.TestCase):
    def setUp(self):
        self.part = np.ones((20, 24), bool)
        self.part[:, 20:] = False
        self.empty = np.zeros_like(self.part)
        self.points = np.array([[4, 4, 2], [4, 14, 2], [14, 14, 1], [9, 9, -2]])
        self.model = Assortment(
            SimpleNamespace(part=self.part, radius=4, limit=0),
            self.points[None, :3, 1::-1].repeat(20, axis=0),
            np.zeros(1, "f"),
            np.ones(1, "f"),
            torch.nn.Identity(),
            2,
            0.6,
            0.95,
        )

    def test_vote_confidence_and_order(self):
        for votes, expected in [
            ([10, 10, -10], [False] * 3),
            ([10, 10, 1], [True, False, False]),
            ([10, 10, 10], [True] * 3),
            ([-10, 10, 10], [False] * 3),
        ]:
            with patch(
                "normal_parts.site_assortment.interiorvec",
                return_value=np.array(votes)[:, None],
            ):
                masks = self.model.review(None, self.empty, self.points)
                self.assertEqual([m.any() for m in masks], expected)

    def test_missing_point_refines_existing_warning_only(self):
        self.points[2, 2] = -1
        self.assertFalse(self.model.review(None, self.empty, self.points)[-1].any())
        prior = self.part.copy()
        prior[1, 22] = True
        a, b, m = self.model.review(None, prior, self.points)
        self.assertIs(a, prior)
        self.assertIs(b, prior)
        self.assertTrue(m[14, 14] and m[1, 22])
        self.assertFalse(m[4, 4])

    def test_skip_extra_or_outside(self):
        for i, j in [(3, 2), (0, 0)]:
            points = self.points.copy()
            points[i, j] = 22
            for mask in self.model.review(None, self.empty, points):
                self.assertIs(mask, self.empty)

    def test_no_region(self):
        self.assertIsNone(Assortment.learn(None, None, None, 7))
