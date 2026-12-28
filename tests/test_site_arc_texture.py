import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_arc_texture import ArcTexture, variation


class ArcTextureTest(unittest.TestCase):
    def setUp(self):
        self.samples = np.tile(np.arange(27, dtype="f"), (2, 128, 1))
        self.rows = np.array([[1, 40, 40], [-1, 70, 70]])
        self.arc = SimpleNamespace(net=None, radii=(15, 22))
        self.prior = np.zeros((100, 100), bool)
        self.prior[5, 5] = True
        self.check = ArcTexture(0.5)

    def test_wraps_across_first_direction(self):
        self.samples[0, -4:] = 0
        self.samples[0, :5] = 0
        field = variation(self.samples, self.arc.radii)
        self.assertEqual(field[0, 0], 0)
        self.assertEqual(field[0, 32], 1)

    def test_rejects_unconfirmed_center_and_retains_ties(self):
        self.samples[1] = 0
        self.check.limit = 1
        self.assertIs(
            self.check.review(self.arc, self.rows, self.samples, self.prior), self.prior
        )

    @patch("normal_parts.site_arc_texture.predict_angles")
    def test_combines_directions_and_preserves_existing_overlap(self, predict):
        self.samples[0, :12] = 0
        logits = np.full((1, 1, 128), -10.0)
        logits[0, 0, 32] = 1
        predict.return_value = logits
        result = self.check.review(self.arc, self.rows, self.samples, self.prior)
        self.assertTrue(result[40, 60])
        self.assertTrue(result[60, 40])
        self.assertFalse(result[5, 5])
        self.assertIs(
            self.check.review(self.arc, self.rows, self.samples, result), result
        )
