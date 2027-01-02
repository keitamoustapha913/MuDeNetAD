import unittest

import cv2 as cv
import numpy as np

from normal_parts import shared_dense_whole as model


class WholeTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((41, 41), "f")
        self.body[18:23, 11:29] = 1
        self.body[14:27, 26:30] = 1
        self.full = np.zeros((41, 54), "f")
        self.full[:, :41] = self.body
        self.full[19:22, 30:48] = 1
        self.mat = np.array([[2.0, 0, 0], [0, 2.0, 0]])
        self.im = np.zeros((100, 120), "B")
        self.old = cv.warpAffine(self.body, self.mat, (120, 100)) > 0.5

    def test_alignment_recovers_rotated_body(self):
        old = np.rot90(self.old)
        score, mat = model.match(old, model.patterns(self.body))
        self.assertGreater(score, 0.85)
        recovered = cv.warpAffine(self.body, mat, old.shape[::-1]) > 0.5
        self.assertGreater((old & recovered).sum() / old.sum(), 0.96)

    def test_empty_and_widely_separated_warnings_skipped(self):
        m = self.old & False
        self.assertIsNone(model.match(m, []))
        m[0, 0] = m[-1, -1] = True
        self.assertIsNone(model.match(m, []))

    def test_low_support_keeps_pose(self):
        np.testing.assert_array_equal(model.align(self.im, self.mat, 29, 18), self.mat)

    def test_intensity_centers_correct_offset(self):
        self.im[41:44, 58:99] = 100
        mat = model.align(self.im, self.mat, 29, 18)
        self.assertAlmostEqual(mat[1, 2], 2)
        np.testing.assert_array_equal(mat[0], self.mat[0])

    def test_completion_preserves_existing_pixels(self):
        self.old[1, 1] = True
        rigid, aligned = model.complete(
            self.body, self.full, self.mat, self.im, self.old
        )
        for out in (rigid, aligned):
            self.assertTrue(out[self.old].all())
            self.assertTrue(out[40, 80])
        np.testing.assert_array_equal(rigid, aligned)

    def test_no_extension_leaves_warning_alone(self):
        for out in model.complete(self.body, self.body, self.mat, self.im, self.old):
            np.testing.assert_array_equal(out, self.old)

    def test_brightness_requires_continuity(self):
        a = np.zeros((2, 41, 54), "B")
        a[0, 20, 31:46] = 80
        a[1, 20, 31:36] = 200
        np.testing.assert_allclose(model.brightness(a), [1, 1 / 3])
        self.assertAlmostEqual(model.cutoff(np.arange(101)), 1)
