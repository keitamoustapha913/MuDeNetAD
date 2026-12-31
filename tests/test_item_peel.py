import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from normal_parts import item_peel as peel


class PeelTests(unittest.TestCase):
    def test_repeatable_local_edits(self):
        tile = np.full((96, 96, 3), 120, "B")
        a, target = peel.peel(tile, np.random.default_rng(42))
        b, mask = peel.peel(tile, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(target, mask)
        self.assertTrue(np.all(tile == 120))
        self.assertTrue(np.any(a[target > 0] != 120))
        outside = cv.dilate(target, np.ones((5, 5), "B")) == 0
        np.testing.assert_array_equal(a[outside], tile[outside])

    def test_only_connected_pixels_and_no_background(self):
        field = np.eye(8, dtype="f")
        field[0, 7] = 1
        self.assertEqual(peel.component(field, 3, 3, 0).sum(), 8)
        self.assertFalse(peel.component(field, 1, 7, 0).any())

    def test_projection_and_abstention(self):
        scores = np.zeros((1, 48, 48), "f")
        scores[0, 20:25, 22:28] = 5
        frames = np.float32([[[0.75, 0, 10], [0, 0.75, 12]]])

        def project(limit):
            return peel.project(scores, frames, limit, 3, (70, 70))

        self.assertFalse(project(5).any())
        self.assertTrue(project(4)[32:37, 32:38].all())
        frames[0, 0, 0] = np.nan
        self.assertFalse(project(4).any())

    def test_outline_chosen_by_overlap(self):
        bank = np.zeros((1, 96, 96, 3), "B")
        truth = np.zeros((96, 96), "f")
        truth[32:64, 32:64] = 1
        field = np.full((1, 1, 48, 48), -1, "f")
        field[0, 0, 16:32, 16:32] = 3
        field[0, 0, 20:28, 20:28] = 5
        with (
            patch.object(peel, "peel", return_value=(bank[0], truth)),
            patch.object(peel.indent, "field", return_value=field),
        ):
            drop, curve = peel.calibrate([], bank)
        self.assertEqual(drop, 3)
        self.assertEqual(curve[2], 1)

    def test_existing_prediction_kept(self):
        prior = np.eye(10, dtype=bool)
        self.assertIs(peel.predict(None, prior, [None]), prior)
