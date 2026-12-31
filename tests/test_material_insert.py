import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.material_insert import Insert, candidate, grid, segment


class InsertTests(unittest.TestCase):
    def test_requires_texture_and_enough_examples(self):
        image = np.zeros((90, 90, 3), "B")
        self.assertIsNone(candidate(image, np.ones(image.shape[:2], bool), 0))
        self.assertIsNone(Insert.fit([image], [image], 42))

    def test_localizes_straight_dark_run_at_two_orientations(self):
        rng = np.random.default_rng(42)
        image = rng.integers(100, 190, (101, 101, 3), dtype="B")
        image[49:52, 19:82, 0] = 30
        for direction in (0, 1):
            view = np.rot90(image, direction)
            score, (x, y, angle) = candidate(view, np.ones(view.shape[:2], bool), 0)
            self.assertGreater(score, 6)
            self.assertLessEqual(abs(y - 50) if not direction else abs(x - 50), 1)
            self.assertLess(abs(np.sin(angle - direction * np.pi / 2)), 0.06)

    def test_segment_restores_orientation_and_ignores_disconnected_pixels(self):
        image = np.zeros((110, 120, 3), "B")

        def network(x):
            field = torch.zeros((1, 1, 81, 21))
            field[0, 0, 35:46, 10] = 1
            field[0, 0, 12, 10] = 1
            return field

        for angle in [0, np.pi / 2]:
            frame = (60, 50, angle)
            np.testing.assert_equal(grid(frame)[40, 10], [60, 50])
            mask = segment(network, image, frame)
            self.assertEqual(mask.sum(), 11)
            self.assertTrue(mask[55, 60] if angle else mask[50, 65])
        self.assertIsNone(segment(torch.nn.Identity(), image, frame))

    def test_existing_prediction_and_calibration_floor(self):
        image = np.zeros((80, 80, 3), "B")
        prior = np.eye(80, dtype=bool)
        model = Insert(prior, 0, 3, None)
        with patch(
            "normal_parts.material_insert.candidate", return_value=(3, None)
        ) as fn:
            self.assertIs(model.fill(image, prior), prior)
            fn.assert_not_called()
            self.assertIsNone(model.propose(image))
