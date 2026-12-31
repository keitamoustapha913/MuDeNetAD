import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.mark_frame import MarkFrame
from normal_parts.mark_frame_check import check_images, training_check
from normal_parts.mark_prediction import RepeatedError
from normal_parts.mark_prediction_check import aligned_samples, compare_masks


class FrameTests(unittest.TestCase):
    def setUp(self):
        image = np.zeros((40, 64, 3), "B")
        image[:30, :14] = 220
        image[36:, 55:] = 90
        self.image = image
        self.train = np.stack([image, image // 2])

    def test_training_and_inference_are_consistent(self):
        for batch in (self.train, self.train[:, :, :40]):
            frame, turns = training_check(batch)
            self.assertEqual(len(set(turns)), 4)
            self.assertEqual(check_images(frame, batch)["mismatched_views"], 0)

    def test_unrelated_shape_is_not_resized(self):
        frame = MarkFrame.fit(self.train)
        with self.assertRaises(ValueError):
            frame.align(self.image[1:])

    def test_return_to_input_coordinates(self):
        frame = MarkFrame.fit(self.train)
        self.assertEqual(frame.turns, 0)
        model = RepeatedError((self.image[:, :, 0] > 0, 2, 0), Mock(), 2, 1, frame)
        view = np.ones((9, 9, 3), "B")
        hits = [((x, 17, 0), view) for x in (4, 12)]
        with patch.object(model, "scan", return_value=(hits, [3, 5])) as scan:
            expected = model.predict(self.image)
            self.assertTrue(expected[17, 4])
            for k in range(1, 4):
                result = model.predict(np.rot90(self.image, k))
                np.testing.assert_array_equal(result, np.rot90(expected, k))
                np.testing.assert_array_equal(scan.call_args.args[0], self.image)

    def test_control_moves_truth_with_held_out_image(self):
        model = RepeatedError((), Mock(), 2, 1, MarkFrame.fit(self.train))
        image = np.rot90(self.image)
        rows = list(
            aligned_samples(
                model,
                [
                    ("real", "001", image, image[:, :, 0] > 0),
                    ("validation", "002", image, None),
                ],
            )
        )
        np.testing.assert_array_equal(rows[0][3], self.image[:, :, 0] > 0)
        self.assertIsNone(rows[1][3])

    def test_preexisting_warning_keeps_original_coordinates(self):
        prior = np.ones(self.image.shape[:2], bool)
        model = RepeatedError((), Mock(), 2, 1, Mock())
        self.assertIs(model.fill(self.image, prior), prior)
        model.frame.align.assert_not_called()

    def test_unaligned_rectangle_cannot_use_transposed_region(self):
        model = RepeatedError((self.image[:, :, 0] > 0, 2, 0), Mock(), 2, 1)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            model.predict(np.rot90(self.image))

    def test_constant_tie_preserves_pixels(self):
        batch = np.zeros((2, 60, 60, 3), "B")
        frame, _ = training_check(batch)
        self.assertEqual(check_images(frame, batch)["mismatched_views"], 0)

    def test_comparison_detects_misplacement_even_when_counts_match(self):
        fixed = Mock()
        fixed.predict.side_effect = lambda image: np.indices(image.shape[:2])[0] == 0
        result = compare_masks(fixed, [self.image[:, :40]])
        self.assertEqual(result["changed_masks"], [1, 1, 1])
        self.assertEqual(result["changed_pixels"], [78, 80, 78])
        with self.assertRaises(ValueError):
            compare_masks(fixed, [])
