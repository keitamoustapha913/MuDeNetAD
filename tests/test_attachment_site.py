import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.attachment import (
    Attachment,
    footprint,
    logits,
    missing,
    sites,
    spacing,
)
from normal_parts.attachment_partner import Partners


class AttachmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs = [(np.zeros(2), i, None) for i in [0, 0, 1, 1]]
        cls.mapping = Partners.fit(pairs, pairs, 42)

    def test_one_model_can_veto_an_absence(self):
        patches = np.zeros((2, 10, 12, 3), "B")

        def absent(x):
            return torch.tensor([[-6.0], [-7.0]])

        def ambiguous(x):
            return torch.tensor([[-2.0], [-9.0]])

        partner = np.array([4.0, -5.0])
        scores = logits((absent, ambiguous), patches)
        np.testing.assert_equal(scores, [-2, -7])
        self.assertIsNone(missing([scores, partner], -3, self.mapping))

    def test_color_only_veto_does_not_invent_a_partner(self):
        def raw(x):
            return torch.tensor([[2.0], [-1.0]])

        model = Attachment(0, 4, 13, (10, 3, 11, 6), None, -3, raw, self.mapping)
        patches = np.zeros((2, 10, 12, 3), "B")
        with patch(
            "normal_parts.attachment.logits", return_value=np.array([-5.0, -6.0])
        ):
            values = model.scores(patches)
        np.testing.assert_equal(values, [0, -6])
        self.assertIsNone(missing([values, np.array([4.0, -5.0])], -3, self.mapping))
        self.assertIsNone(missing([np.array([-7.0, -6.0]), values], -3, self.mapping))

    def test_requires_unambiguous_partner_and_below_floor(self):
        a, b, c = np.array([-5.0, -4.0]), np.array([3.0, -4.0]), np.array([2.0, 1.0])
        self.assertEqual(missing([a, b], -3, self.mapping), (0, 0))
        self.assertEqual(missing([b[::-1], a], -3, self.mapping), (1, 1))
        for partner in (c, a, b[:1]):
            self.assertIsNone(missing([a, partner], -3, self.mapping))
        self.assertIsNone(missing([a, b], -4, self.mapping))
        self.assertIsNone(Attachment.fit(None, 42))

    def test_learn_spacing_and_color_covariance(self):
        im = np.tile((np.arange(81) % 13).astype("B")[:, None, None], (1, 32, 3))
        side = (im, 52, 40, 58)
        self.assertEqual(spacing([side], 4), 13)
        rows, patches = sites(side, 13)
        np.testing.assert_equal(rows, [-19.5, -6.5, 6.5, 19.5])
        groups = []
        for i in range(4):
            p = patches.copy()
            p[i, 3:9, 10:21] = i * 60
            groups.append((p, i, np.full(3, i * 60, dtype=float)))
        self.assertEqual(footprint(groups), (10, 3, 11, 6))
        self.assertIsNone(footprint(groups[:1]))

    def test_rotated_reflected_position_and_prior(self):
        image = np.zeros((160, 81, 3), "B")
        side = (np.zeros((81, 32, 3), "B"), 26, 40, 58)
        model = Attachment(1, 4, 13, (10, 3, 11, 6), None, -3, None, self.mapping)
        prior = np.zeros(image.shape[:2], bool)
        with (
            patch("normal_parts.attachment.sides", return_value=[side, side]),
            patch(
                "normal_parts.attachment.Attachment.scores",
                side_effect=[np.array([-2, 4]), np.array([-5, -6])],
            ),
        ):
            found = model.fill(image, prior)
            self.assertIs(model.fill(image, found), found)
        expected = np.zeros((81, 160), bool)
        expected[44:50, 113:124] = True
        np.testing.assert_equal(np.rot90(found), expected)
