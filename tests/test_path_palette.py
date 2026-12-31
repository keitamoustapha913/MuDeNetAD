import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.path_palette import codes, discover, histogram, palette, targets
from normal_parts.path_palette_results import compare


class PaletteTests(unittest.TestCase):
    def setUp(self):
        self.crops = []
        for i, c in enumerate(np.eye(3, dtype="B") * 255):
            im = np.zeros((80, 100, 3), "B")
            im[30 + i : 35 + i] = c
            self.crops.append((4, im))
        self.prior = palette(self.crops)

    def test_offsets_and_width(self):
        for i, crop in enumerate(self.crops):
            x, y, width = discover(crop, self.prior)
            np.testing.assert_array_equal(x, np.arange(8, 208))
            np.testing.assert_allclose(y, 64.5 + 2 * i, atol=0.01)
            self.assertEqual(width, 10)

    def test_permuted_colors_and_mirrored_path(self):
        changed = [(start, im[::-1, :, ::-1]) for start, im in self.crops]
        prior = palette(changed)
        for before, after in zip(self.crops, changed, strict=True):
            _, y, width = discover(before, self.prior)
            _, reversed_y, new_width = discover(after, prior)
            np.testing.assert_allclose(reversed_y, 159 - y, atol=0.01)
            self.assertEqual(width, new_width)

    def test_common_background_does_not_win(self):
        im = self.crops[0]
        self.assertIsNone(discover(im, np.zeros_like(self.prior)))
        self.assertIsNotNone(discover(im, self.prior))

    def test_uniform_palette_abstains(self):
        self.assertIsNone(discover(None, self.prior))
        crop = self.crops[0]
        self.assertIsNone(discover(crop, palette([crop])))

    def test_histograms_normalize_number_of_columns(self):
        _, p = self.crops[0]
        np.testing.assert_array_equal(histogram(codes(p)), histogram(codes(p[:, :55])))

    @patch("normal_parts.straight_detail.trace", side_effect=AssertionError)
    @patch("normal_parts.path_student.crop", side_effect=lambda p: p)
    def test_no_tracker_or_validation_leak(self, extract, teacher):
        prior, labels = targets(
            {"train": self.crops, "validation": self.crops[:1], "test": None}
        )
        np.testing.assert_array_equal(prior, self.prior)
        self.assertEqual(len(labels["validation"]), 1)
        self.assertEqual(extract.call_count, 4)
        teacher.assert_not_called()


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.base = {"item": (12, [[0, 0], [4, 6]])}
        self.previous = {"item": (12, [[4, 6], [3, 5]])}
        self.run = {
            "width": 10,
            "floor": 0.3,
            "limits": [[1] * 4] * 2,
            "errors": [0.4],
            "images": {"item": [12, [[[None, 2, 1, 1], [4, 8]], None]]},
        }
        self.record = {"turns": 0, "runs": {"42": self.run}, "raw_errors": [None]}

    def audit(self):
        return compare(self.base, self.previous, self.record, 42)["item"][1]

    def test_no_previous_fallback(self):
        self.assertEqual(self.audit(), [[3, 5], [4, 8], [0, 0]])

    def test_no_overwrite(self):
        self.base["item"] = (12, [[2, 2], [2, 2]])
        self.assertEqual(self.audit()[-2:], [[2, 2], [2, 2]])

    def test_nonfinite_calibration(self):
        self.run["errors"][0] = float("nan")
        with self.assertRaises(ValueError):
            self.audit()

    def test_threshold_equality(self):
        self.run["limits"][0][1] = 2
        with self.assertRaises(ValueError):
            self.audit()
