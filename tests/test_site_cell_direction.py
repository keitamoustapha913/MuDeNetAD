import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_cell_direction as direction


class CellDirectionTest(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((129, 129), "f")
        self.body[59:70, 46:83] = 1
        self.body[54:75, 44:49] = 1
        self.body[52:77, 80:85] = 1
        self.tip = np.zeros_like(self.body)
        self.tip[63:66, 86:118] = 1
        self.model = (2, [(self.body, self.tip)])
        self.image = np.zeros((*self.body.shape, 3), "B")
        self.image[self.body > 0] = (20, 180, 245)
        self.image[self.tip > 0] = (60, 80, 105)

    def test_declines_without_evidence(self):
        self.tip.fill(0)
        self.assertIsNone(direction.train_review([], None, 0, self.model, 7))
        self.assertIsNone(
            direction.complete(
                None, self.image, self.body, self.body, 2, None, self.model
            )
        )

    def test_training_repeatable_and_brightness_invariant(self):
        state = torch.random.get_rng_state()

        def infer(offset):
            net = direction.fit([self.image], self.model, 7, steps=4)
            return direction.evidence(net, self.image.astype("f") + offset)

        np.testing.assert_allclose(infer(0), infer(5), atol=1e-6)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_ambiguous_or_perpendicular_signal_declines(self):
        center = np.array([82.0, 64.0])
        with patch.object(
            direction, "evidence", side_effect=lambda _, v: np.float32(v[..., 0] > 30)
        ):
            self.assertIsNone(
                direction.direction(None, self.image, center, np.array([0.0, 1.0]), 36)
            )
            self.assertIsNone(
                direction.direction(
                    None, self.image * 0, center, np.array([1.0, 0.0]), 36
                )
            )

    def test_rotated_fragment_projects_away_from_surviving_extension(self):
        fragment = np.uint8(self.body).copy()
        fragment[:, :79] = 0
        with patch.object(
            direction, "evidence", side_effect=lambda _, v: np.float32(v[..., 0] > 30)
        ):
            for k in range(4):
                labels = np.rot90(fragment, k)
                center = np.column_stack(np.where(labels)[::-1]).mean(0)
                im = np.rot90(self.image, k).copy()
                prediction = direction.complete(
                    None, im, labels, labels, 1, center, self.model
                )
                self.assertIsNotNone(prediction)
                aligned = np.rot90(prediction, -k)
                self.assertTrue(aligned[64, 60])
                self.assertFalse(aligned[64, 100])
