import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import live_context as context


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((32, 64, 3), "B")
        self.empty = np.zeros((32, 64), bool)
        self.field = np.zeros((8, 16), "f")
        self.memory = Mock()
        self.memory.score.return_value = self.field
        self.texture = Mock()
        self.texture.score.return_value = self.field
        self.model = context.Context(self.memory, 2, self.texture, 4, ())

    def test_existing_outline_is_unchanged(self):
        self.empty[3, 4] = True
        self.assertIs(self.model.predict(self.image, self.empty), self.empty)
        self.memory.score.assert_not_called()
        self.texture.score.assert_not_called()

    def test_color_must_exceed_calibration_and_meet_floor(self):
        self.field[2, 3] = 2
        self.assertIs(self.model.predict(self.image, self.empty), self.empty)
        self.model.color_limit = 1
        self.field[2, 3] = 1.99
        self.assertIs(self.model.predict(self.image, self.empty), self.empty)
        self.field[2, 3] = 2
        self.assertTrue(self.model.predict(self.image, self.empty)[8, 12])

    def test_strongest_confirmed_scale_uses_matching_field(self):
        first = self.field.copy()
        first[1, 2] = 5
        second = self.field.copy()
        second[5, 10] = 7
        self.model.neighbors = (lambda _: (1.7, first), lambda _: (2.1, second))
        mask = self.model.predict(self.image, self.empty)
        self.assertEqual(mask.shape, self.empty.shape)
        self.assertTrue(mask[20, 40])
        self.assertFalse(mask[4, 8])

    def test_partner_can_veto(self):
        with (
            patch.object(context.conflict, "fit", side_effect=[1, 2]),
            patch.object(
                context.conflict,
                "score",
                side_effect=[np.array([s]) for s in (1, 2, 4, 3)],
            ),
        ):
            predict = context.fit_neighbors([self.image], [self.image], 42, 2)
            self.model.neighbors = (predict,)
            self.assertIs(self.model.predict(self.image, self.empty), self.empty)

    def test_abstain_without_positive_calibration(self):
        with (
            patch.object(context.conflict, "fit", return_value=None),
            patch.object(context.conflict, "score", return_value=self.field),
        ):
            self.assertIsNone(context.fit_neighbors([self.image], [self.image], 7, 6))
