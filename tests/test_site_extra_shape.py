import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.site_extra_shape import ExtraShape, aligned, subtract


class ExtraShapeTests(unittest.TestCase):
    def setUp(self):
        self.body = np.ones((9, 15), bool)
        self.body[:3, 3:12] = self.body[-3:, 3:12] = False
        self.prior = np.zeros((30, 50), bool)
        self.prior[:9, :15] = self.body
        self.prior[16:25, 30:39] = True
        self.bank = [np.pad(self.body.astype("f"), ((3, 3), (0, 0)))]

    def test_fill_only_changes_the_synthetic_copy(self):
        original = self.body.copy()
        self.assertGreater(aligned(self.body, True).mean(), aligned(self.body).mean())
        np.testing.assert_array_equal(original, self.body)
        np.testing.assert_allclose(aligned(original), aligned(original.T), atol=1e-5)

    def test_remove_familiar_part_at_edge(self):
        expected = self.prior.copy()
        expected[:9] = False
        np.testing.assert_array_equal(subtract(self.prior, self.bank), expected)
        self.assertEqual(self.prior.sum(), 162)

    def test_require_excess_material_and_unusual_residual(self):
        mass = Mock()
        mass.predict.return_value = self.prior
        model = ExtraShape(81, self.bank, Mock(return_value=torch.tensor(0.5)), 0.5)
        self.assertIs(model.predict(mass, None, self.prior), self.prior)
        model.limit = 0.4
        refined = model.predict(mass, None, self.prior)
        self.assertTrue(refined[16:25, 30:39].all())
        self.assertFalse(refined[:9].any())
        mass.predict.return_value = np.zeros_like(self.prior)
        self.assertIs(model.predict(mass, None, self.prior), self.prior)
        empty = np.zeros_like(self.prior)
        self.assertIs(model.predict(None, None, empty), empty)
