import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.material_insert import Insert, ShortContext, candidate, grid, segment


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

    def test_short_context_requires_both_signals(self):
        image = np.zeros((100, 100, 3), "B")
        area = np.ones(image.shape[:2], bool)
        frame = (50, 50, 0)
        context = ShortContext(None, 4, 0.5)
        with (
            patch("normal_parts.material_insert.candidate") as find,
            patch("normal_parts.material_insert.ratings") as score,
        ):
            find.return_value = (4, frame)
            self.assertIsNone(context.locate(image, area, 0))
            score.assert_not_called()
            find.return_value = (5, frame)
            score.return_value = [0.5]
            self.assertIsNone(context.locate(image, area, 0))
            score.return_value = [1]
            self.assertEqual(context.locate(image, area, 0), frame)
            self.assertEqual(score.call_args.args[1][0].shape, (33, 13, 3))

    def test_short_calibration_keeps_validation_out_of_training(self):
        train = [np.full((100, 100, 3), i, "B") for i in [3, 5]]
        valid = [np.full_like(train[0], 8)]
        area = np.ones((100, 100), bool)
        with (
            patch(
                "normal_parts.material_insert.candidate",
                side_effect=[(v, (50, 50, 0)) for v in [3, 5, 8]],
            ),
            patch("normal_parts.material_insert.verifier") as fit,
            patch(
                "normal_parts.material_insert.ratings",
                return_value=np.array([-2, -1, 2]),
            ),
        ):
            context = ShortContext.fit(train, valid, area, 0, 42)
            self.assertEqual([p.mean() for p in fit.call_args.args[0]], [3, 5])
            self.assertEqual((context.contrast, context.confidence), (8, 2))

    def test_existing_long_segment_takes_priority(self):
        image = np.zeros((100, 100, 3), "B")
        mask = np.eye(100, dtype=bool)
        model = Insert(mask, 0, 3, None, ShortContext(None, 1, 1))
        with (
            patch(
                "normal_parts.material_insert.candidate", return_value=(5, (50, 50, 0))
            ),
            patch("normal_parts.material_insert.segment", return_value=mask),
            patch.object(model.context, "locate") as locate,
        ):
            self.assertIs(model.propose(image), mask)
            locate.assert_not_called()
