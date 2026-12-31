import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts import mobile_selection as selection
from normal_parts import mobile_selection_check as audit
from normal_parts.live_inventory import fit_mobile


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.spec = (0.4, 1, 80, 7.0, 2, 30.0)
        self.images = np.stack([np.full((72, 72), v, "B") for v in (80, 160, 240)])
        for im in self.images:
            for x in (20, 50):
                cv.circle(im, (x, 32), 6, int(im[0, 0]) // 4, -1)

    def test_correct_native_view_preserves_count_and_polarity(self):
        view = selection.choose(self.images, self.spec)
        self.assertEqual(view.reference, 160)
        self.assertEqual(view.spec[0], 1)
        self.assertEqual(view.spec[4], 2)
        self.assertEqual(view.spec[1], 1)
        for im in self.images:
            np.testing.assert_equal(view.transform(im), self.images[1])

    def test_no_proposal_or_incompatible_scale(self):
        self.assertIsNone(selection.choose(self.images, (0,)))
        spec = (0.3, 1, 80, 3.0, 2, 12.0)
        self.assertIsNone(selection.choose(self.images, spec).reference)

    def test_keep_raw_on_tie(self):
        spec = (1, *self.spec[1:])
        self.assertIsNone(selection.choose(self.images, spec).reference)

    def test_holdout_rejects_spurious_extra_peak(self):
        view = selection.View(self.spec)
        points = np.zeros((3, 12, 3))
        points[:, :2, 2] = 3
        cal = (None, None, {"threshold": 1})
        with (
            patch.object(selection.mobile, "calibrate", return_value=cal),
            patch.object(selection.mobile, "scan", return_value=points),
        ):
            self.assertIs(selection.calibrate(self.images, self.images, view, 42), cal)
            points[:, 2, 2] = 2
            self.assertIsNone(selection.calibrate(self.images, self.images, view, 42))

    def test_weak_initial_count_reaches_neural_calibration(self):
        color = np.repeat(self.images[..., None], 3, axis=-1)
        with (
            patch.object(selection.mobile, "discover", return_value=self.spec),
            patch.object(selection, "calibrate", return_value=None) as fit,
        ):
            self.assertIsNone(fit_mobile(color, color, 7))
            fit.assert_called_once()

    def test_inventory_requires_total_and_each_type(self):
        points = np.zeros((3, 12, 3))
        points[:, :2, 2] = 2
        points[1, 2, 2] = 2
        types = np.array([[[1, 0], [0, 1]], [[1, 0], [0, 1]], [[1, 0], [1, 0]]])
        cal = (
            None,
            lambda _: types,
            {"threshold": 1, "classes": 2, "expected": [1, 1]},
        )
        with (
            patch.object(selection.mobile, "scan", return_value=points),
            patch.object(selection.mobile, "patches", return_value=types),
        ):
            self.assertEqual(
                audit.check_counts(self.images, cal, 2),
                {"photos": 3, "count": 2, "inventory": 1},
            )
