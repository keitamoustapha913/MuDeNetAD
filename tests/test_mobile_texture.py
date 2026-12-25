"""Normal attachment supervision, residual grouping and alarm calibration."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.mobile_texture import MobileTexture, example, strongest, train_texture


class MobileTextureTests(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((96, 128, 3), "uint8")
        self.im[44:53, 12:98] = 220
        self.primary = np.float32([[12, 48]])
        self.compact = np.float32([[86, 48, 1]])

    def test_attachment_omits_landmark_families(self):
        row = example(self.im, self.primary, self.compact, 10)
        self.assertEqual(row.shape, self.im.shape)
        self.assertEqual(row[48, 12, 2], 0)
        self.assertEqual(row[48, 86, 2], 0)
        self.assertEqual(row[48, 45, 2], 1)

    def test_training_handles_empty_and_positive_examples(self):
        row = example(self.im, self.primary, self.compact, 10)
        model = train_texture(np.stack([row, row * 0]), seed=2, steps=2)
        out = model.raw(row[:, :, :2].copy())
        self.assertEqual(out.shape, (48, 64))
        self.assertTrue(np.isfinite(out).all())

    def test_grouping_counts_only_original_evidence(self):
        m = np.zeros((80, 80), bool)
        self.assertEqual(strongest(m)[0], 0)
        m[10:12, 10:12] = True
        m[11, 19] = True
        m[61:63, 61:63] = True
        score, selected = strongest(m)
        self.assertEqual(score, 5)
        self.assertEqual(selected.sum(), 5)
        self.assertFalse(selected[61, 61])
        self.assertFalse(selected[11, 15])

    def test_calibration_excludes_equal_scores(self):
        model = MobileTexture()
        m = np.zeros((80, 80), bool)
        m[20:40, 20] = m[20:40, 30] = True
        model.score = Mock(return_value=(40, m))
        model.limit = 40
        self.assertIsNone(model.predict(self.im, self.compact))
        model.limit = 39
        result = model.predict(self.im, self.compact)
        self.assertTrue(result[30, 25])
        self.assertFalse(result[5, 5])

    def test_only_unexplained_interior_pixels_contribute(self):
        model = MobileTexture()
        model.radius = 10
        model.interior = np.zeros(self.im.shape[:2], bool)
        model.interior[20:80] = True
        model.landmarks = Mock()
        model.landmarks.locate.return_value = (np.float32([[12, 48], [55, 48]]), None)
        model.net = Mock()
        response = np.zeros_like(model.interior, "f")
        response[48, 35] = 1
        model.net.raw.return_value = response
        evidence = np.zeros_like(response)
        evidence[48, [12, 35, 55, 86]] = 30
        evidence[5, 20] = 30
        with patch(
            "normal_parts.mobile_texture.features", return_value=(self.im, evidence)
        ):
            score, mask = model.score(self.im, self.compact)
        self.assertEqual(score, 1)
        self.assertTrue(mask[48, 55])
