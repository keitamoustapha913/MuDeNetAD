import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_indent as ind


class IndentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [np.full(n, 4) for n in (200, 100, 200, 100)]
        self.image = np.zeros((140, 240, 3), "B")
        self.empty = np.zeros(self.image.shape[:2], bool)
        self.model = ind.Indent(SimpleNamespace(radius=10), None, np.zeros(4))
        self.prob = np.ones((4, 256))
        self.base = self.prob * 0.4

    def test_scale_and_trim_corner_artifacts(self):
        self.rows[0][0] = 100
        x = ind.encode(self.rows, 10)
        self.assertEqual(x.shape, (4, 256))
        np.testing.assert_allclose(x, 0.4)

    def test_score_uses_physical_length(self):
        with patch.object(ind, "response", return_value=(self.prob, self.base * 0)):
            scores = ind.score_rows(None, [[a + 10 for a in self.rows]], 10)
        np.testing.assert_allclose(scores, [[200, 100, 200, 100]], rtol=1e-5)

    def test_project_gap_from_bottom_edge(self):
        self.rows[2][80:110] = 22
        frame = (np.array([20, 20]), np.eye(2), np.array([200, 100]))
        with patch.object(ind.be, "frame", return_value=frame):
            m = ind.project(
                self.image,
                self.rows,
                10,
                self.prob,
                self.base,
                [False, False, True, False],
            )
        self.assertTrue(m[105, 120])
        self.assertFalse(m[119, 120] or m[30, 120] or m[105, 180])

    def test_unrelated_warning_survives(self):
        prior = self.empty.copy()
        prior[50:100] = True
        patch_mask = self.empty.copy()
        patch_mask[90:110, 80:110] = True
        self.rows[2][80:110] = 22
        with (
            patch.object(ind, "response", return_value=(self.prob, self.base)),
            patch.object(ind, "project", return_value=patch_mask),
        ):
            for m in self.model.review(self.image, prior, self.rows):
                np.testing.assert_array_equal(m, prior)
            a, b = self.model.review(self.image, self.empty, self.rows)
            np.testing.assert_array_equal(a, patch_mask)
            np.testing.assert_array_equal(b, patch_mask)

    def test_missing_enclosure_is_inactive(self):
        self.assertIsNone(ind.Indent.learn(None, [self.image], [self.image], 42))
        self.assertFalse(
            any(m.any() for m in self.model.review(self.image, self.empty, None))
        )

    def test_calibration_protects_every_validation_side(self):
        with patch.object(
            ind,
            "score_rows",
            side_effect=[
                np.array([[2, 7, 3, 1], [1, 1, 1, 1]]),
                np.array([[3, 4, 8, 2]]),
            ],
        ):
            np.testing.assert_equal(ind.calibrate(None, [], [], 10), np.full(4, 8))
