import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.path_student import decode, interruption_error, patches, track
from normal_parts.path_student_results import compare


class RowModel(torch.nn.Module):
    def forward(self, x):
        return 20 * x[:, :1]


class CenterTests(unittest.TestCase):
    def setUp(self):
        self.patch = np.zeros((48, 64, 3), "B")
        self.patch[20] = 255

    def test_interpolate_uncertain_columns(self):
        from normal_parts.path_student import bridge

        y = np.array([3, 40, 40, 9], "f")
        conf = np.array([0.5, 0.1, 0.1, 0.5])
        np.testing.assert_array_equal(bridge(y, conf, 0.5), [3, 5, 7, 9])
        self.assertIsNone(bridge(y, conf, 0.6))
        np.testing.assert_array_equal(bridge(y, conf, 0.1), y)

    def test_return_to_source_grid(self):
        for reflect in (False, True):
            x, y, width = decode(RowModel(), 5, self.patch, 8, reflect, 1.0)
            np.testing.assert_array_equal(x, np.arange(10, 138))
            np.testing.assert_allclose(y, 40.5, atol=0.0001)
            self.assertEqual(width, 8)

    @patch("normal_parts.path_student.support_bounds", return_value=None)
    def test_missing_support(self, _):
        self.assertIsNone(track(RowModel(), np.zeros((128, 256, 3), "B"), 8))

    @patch("normal_parts.path_student.support_bounds")
    def test_inference_without_rule_based_trajectory(self, bounds):
        bounds.return_value = np.array([[4, 0, 10], [60, 0, 10]])
        im = np.repeat(np.repeat(self.patch, 2, axis=0), 2, axis=1)
        with patch("normal_parts.straight_detail.trace", side_effect=AssertionError):
            x, y, _ = track(RowModel(), im, 10)
        self.assertEqual(x[0], 20)
        np.testing.assert_allclose(y, 40.5, atol=0.001)

    def test_pseudo_labels_and_crop_share_origin(self):
        im = np.repeat(np.repeat(self.patch, 2, axis=0), 2, axis=1)
        teacher = (np.arange(128), np.full(128, 40.5), 10)
        for crop, target in patches([im], [teacher], 7):
            np.testing.assert_array_equal(crop[:, :, 0].argmax(0), target)

    @patch("normal_parts.path_student.crop")
    def test_hidden_columns_only(self, crop):
        crop.return_value = 0, self.patch
        teacher = (np.arange(128), np.full(128, 40.5), 10)
        errors = interruption_error(RowModel(), [None], [teacher], 10)
        self.assertGreater(errors[0], 25)
        self.assertEqual(self.patch[20].min(), 255)


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.base = {"item": (10, [[0, 0], [4, 6]])}
        self.run = {
            "limits": [[1] * 4] * 4,
            "floor": 0.3,
            "errors": [[1, 2]] * 4,
            "images": {"item": [10, [None, None, None, [[2, 1, 1, 1], [6, 8]]]]},
        }
        self.record = {"width": 10, "turns": 0, "runs": {"42": self.run}}

    def audit(self):
        return compare(self.base, self.record, 42)["item"][1]

    def test_no_inheritance_from_previous_tracker(self):
        self.assertEqual(self.audit(), [[4, 6], [0, 0], [0, 0], [0, 0], [6, 8]])
        self.run["images"].clear()
        self.assertEqual(self.audit()[-1], [0, 0])

    def test_preserve_upstream(self):
        self.base["item"] = (10, [[3, 4], [3, 4]])
        self.assertTrue(all(m == [3, 4] for m in self.audit()))

    def test_reject_equal_peak(self):
        self.run["limits"][-1][0] = 2
        with self.assertRaises(ValueError):
            self.audit()

    def test_reject_invalid_error(self):
        self.run["errors"][0][0] = np.nan
        with self.assertRaises(ValueError):
            self.audit()


class InferenceTests(unittest.TestCase):
    def test_return_to_original_orientation(self):
        from normal_parts.path_student import localize

        image = np.zeros((80, 45, 3), "B")
        old = np.zeros(image.shape[:2], bool)
        mask = old.copy()
        mask[23, 17] = True
        with (
            patch("normal_parts.path_student.track", return_value=None) as tracker,
            patch("normal_parts.straight_detail.localize", return_value=np.rot90(mask)),
        ):
            result = localize(image, old, None, None, 10, 0.25, 1)
            np.testing.assert_array_equal(result, mask)
            self.assertEqual(tracker.call_args.args[1].shape, (45, 80, 3))
            self.assertEqual(tracker.call_args.kwargs["floor"], 0.25)
            self.assertIs(localize(image, mask, None, None, 10, 0.25, 1), mask)
            tracker.assert_called_once()
