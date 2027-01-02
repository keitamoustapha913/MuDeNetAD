import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_nested_motion import (
    Inspector,
    Nested,
    features,
    footprint,
    jitter,
    measure,
    place,
    split,
    train,
)


class NestedTests(unittest.TestCase):
    def setUp(self):
        self.prior = np.zeros((80, 80), bool)
        self.model = Nested(
            None,
            None,
            (),
            [np.eye(9, dtype="B")],
            lambda x: [3.0],
            2.0,
            1.0,
            4.0,
            4.0,
            np.array([0.6, 0.6]),
            np.array([8.0, 8.0, 0.5]),
            np.array([12.0, 12.0, 1.0]),
            np.array([10.0, 10.0]),
        )

    def test_select_enclosed_variation(self):
        templates = np.zeros((2, 80, 80, 3), "B")
        templates[1, :10] = 255
        self.assertIsNone(split(templates))
        templates[1, 30:50, 25:45] = 255
        inside, frame = split(templates)
        self.assertEqual(inside.sum(), 400)
        self.assertFalse(frame[25, 22])
        self.assertFalse((inside & frame).any())
        self.assertIsNone(footprint(templates[0], inside))

    def test_measure_relative_shift(self):
        rng = np.random.default_rng(42)
        image = np.zeros((100, 100, 3), "B")
        t = rng.integers(10, 220, (60, 60, 3), dtype="B")
        inner = np.zeros((60, 60), "B")
        inner[20:40, 20:40] = 1
        outer = np.ones_like(inner)
        outer[8:52, 8:52] = 0
        image[20:80, 20:80] = t
        image[40:60, 40:60] = 0
        image[45:65, 48:68] = t[20:40, 20:40]
        measured = measure(image, t, (inner, outer))
        np.testing.assert_array_equal(measured[:, :2], [[28, 25], [20, 20]])

    def test_learned_relation_and_rng(self):
        x = np.arange(20)
        pairs = np.stack([x, x, np.ones(20)], axis=1)
        rows = np.stack([pairs, pairs], axis=1)
        state = torch.get_rng_state()
        score = train(rows, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        broken = rows.copy()
        broken[:, 0, 0] += 12
        self.assertGreater(score(broken).min(), score(rows).max())
        shifted = rows.copy()
        shifted[:, :, :2] += 5
        torch.testing.assert_close(
            features(torch.tensor(rows)), features(torch.tensor(shifted))
        )
        self.assertEqual(jitter(rows).shape, (180, 2, 3))
        self.assertTrue((rows[:, 0] == rows[:, 1]).all())

    @patch("normal_parts.shared_nested_motion.locate")
    def test_confidence_and_precedence(self, locate):
        pair = np.array([[20, 10, 0.9], [10, 10, 0.9]])
        locate.return_value = (0, np.array([0, 0]), pair, np.array([20, 10, 0.9]))
        outputs = self.model.options(None, self.prior)
        self.assertEqual(outputs["joint"].sum(), 18)
        self.assertEqual(outputs["weighted"].sum(), 18)
        self.assertEqual(outputs["whole"].sum(), 162)
        self.assertEqual(outputs["expected"].sum(), 9)
        pair[0, 2] = 0.2
        self.assertEqual(self.model.options(None, self.prior)["joint"].sum(), 162)
        self.assertFalse(self.prior.any())

    def test_clips_moved_mask_at_image_boundary(self):
        mask = place((4, 4), np.ones((4, 4), "B"), [[-2, -2]])
        self.assertEqual(mask.sum(), 4)
        self.assertFalse(mask[-1].any())

    def test_existing_predictions_untouched(self):
        self.prior[0, 0] = True
        self.assertIs(self.model.options(None, self.prior)["joint"], self.prior)
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(None), self.prior)
