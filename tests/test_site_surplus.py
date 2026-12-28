import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.site_surplus import Surplus, band, signatures


class SurplusTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((3, 80, 128), "f")
        self.peaks = np.array([[5, 20, 20], [5, 60, 20], [5, 100, 20]])
        self.mask = np.zeros((65, 130), "B")
        for point in self.peaks[:, 1:]:
            cv.circle(self.mask, tuple(point), 10, 1, -1)
        self.mask = self.mask.astype(bool)
        self.model = Surplus(
            SimpleNamespace(count=2, radius=5),
            lambda x: torch.tensor([[1], [-1], [1]]),
            1,
            signatures(self.rows),
            1,
            100,
            [(8, 20), (10, 22)],
        )

    def test_only_overrepresented_type_keeps_its_rim(self):
        a, b = self.model.review(self.mask, self.peaks, self.rows)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(a[20, 28] and a[20, 108])
        self.assertFalse(a[20, 20] or a[20, 68])

    def test_unrelated_warning_is_unchanged(self):
        self.mask[20, 21] = False
        for m in self.model.review(self.mask, self.peaks, self.rows):
            np.testing.assert_array_equal(m, self.mask)

    def test_keep_attached_warning_for_bright_impostor(self):
        self.rows[2] = 180
        self.mask[26:40, 14:27] = True
        a, b = self.model.review(self.mask, self.peaks, self.rows)
        np.testing.assert_array_equal(a, self.mask)
        self.assertTrue(b[20, 20] and b[38, 20])
        self.assertFalse(b[20, 100] or b[20, 60])

    def test_keep_unusual_object_with_dark_center(self):
        self.rows[1, 10:] = 180
        _, b = self.model.review(self.mask, self.peaks, self.rows)
        self.assertTrue(b[20, 60])
        self.assertFalse(b[20, 20])

    def test_flat_profiles_have_no_band(self):
        self.assertIsNone(band(self.rows))
        self.rows[:, 11:24] = 100
        self.assertEqual(band(self.rows), (11, 24))

    def test_low_validation_agreement_disables_review(self):
        with patch("normal_parts.site_surplus.analyze", return_value=(None, 1, 0.6)):
            self.assertIsNone(
                Surplus.fit(self.model.pop, self.rows[None], self.rows[None], 42)
            )
