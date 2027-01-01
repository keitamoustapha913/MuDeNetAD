import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from normal_parts.shared_refit import Inspector, Refit, refine


class RefitTest(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((61, 61))
        self.body[27:34, 10:51] = 180
        self.body[20:41, 10:14] = 220
        self.crop = self.body.astype("B")
        self.crop[:, 36:] = 0
        self.mat = np.eye(2, 3)

    def test_find_break(self):
        score, mapping, cut, _ = refine(self.crop, self.mat, self.body, [0])
        self.assertAlmostEqual(score, 1)
        self.assertEqual(cut, 35)
        np.testing.assert_array_equal(mapping, self.mat)

    def test_angular_search(self):
        rot = cv.getRotationMatrix2D((20, 30), 7, 1)
        image = cv.warpAffine(self.crop, rot, (61, 61))
        fixed = refine(image, self.mat, self.body, [0])
        fit = refine(image, self.mat, self.body, range(-8, 9))
        self.assertGreater(fit[0], fixed[0])
        self.assertLessEqual(abs(fit[2] - 35), 1)

    def test_zero_support_and_ineligible(self):
        self.assertIsNone(refine(self.crop * 0, self.mat, self.body, [0]))
        self.assertIsNone(Refit.learn(None, [], []))
        prior = self.crop > 0
        self.assertIs(
            Inspector(SimpleNamespace(predict=lambda im: prior), None).predict(
                self.crop
            ),
            prior,
        )

    def test_complete_only_missing_extension_side(self):
        parts = SimpleNamespace(body=np.zeros((31, 31)), typical=400, limit=0.75)
        extension = np.zeros_like(self.body, bool)
        extension[30, 51:58] = True
        obj = Refit(parts, [np.s_[:, :]], self.body, extension, None)
        prior = self.crop > 0
        parts.match = lambda im: (1, (self.mat * 2, 1, 0, self.crop))
        self.assertIs(obj.options(self.crop, prior)["complete"], prior)
        parts.match = lambda im: (1, (self.mat * 2, -1, 0, self.crop))
        z = obj.options(self.crop, prior)["complete"]
        self.assertTrue(z[30, 55])
        self.assertTrue(z[30, 42])
        self.assertFalse(z[30, 22])
