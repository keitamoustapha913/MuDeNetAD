import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_amount import AmountReview, TextureAmount, features, training


class AmountTests(unittest.TestCase):
    def test_no_evidence(self):
        self.assertIsNone(TextureAmount.learn([], [], 1))
        self.assertIsNone(training([], [], np.array([20, 40]), 9))

    def test_orientation(self):
        im = np.random.default_rng(42).integers(0, 256, (73, 73, 3), dtype="B")
        a = features(im, 9)
        self.assertEqual(a.shape, (37, 37, 14))
        np.testing.assert_allclose(features(np.rot90(im), 9), np.rot90(a), atol=2e-6)

    def test_preserve_local(self):
        mask = np.eye(10, dtype=bool)
        prior, model = Mock(), Mock()
        prior.predict.return_value = mask
        self.assertIs(AmountReview(prior, model).predict(None), mask)
        model.options.assert_not_called()

    def test_empty(self):
        prior, model = Mock(), Mock()
        prior.predict.return_value = np.zeros((10, 10), bool)
        mask = np.ones((10, 10), bool)
        model.options.return_value = [("low", mask)]
        self.assertIs(AmountReview(prior, model).predict(None), mask)
        self.assertFalse(AmountReview(prior, None).predict(None).any())

    def test_validation_minimum_is_normal(self):
        model = TextureAmount(None, None, (12, 10, 20))
        with patch("normal_parts.shared_amount.mass", return_value=20):
            self.assertEqual(list(model.options(np.zeros((40, 40, 3), "B"))), [])
