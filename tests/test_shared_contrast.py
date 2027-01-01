import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.shared_contrast import Inspector, Review, trim


class TestContrast(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 80, 3), "B")
        self.prior = np.zeros((80, 80), bool)
        self.prior[:32, :32] = True
        self.model = Mock(limit=1, local_limit=1)
        self.model.scores.return_value = (1, 1, 1, 0, 0)
        self.print = Mock(
            model=self.model, refs=[SimpleNamespace(box=np.array([0, 0, 8, 8]))]
        )
        self.local = np.zeros_like(self.prior)
        self.local[40:42, 50:55] = True
        self.print.options.return_value = {"complete": self.local}
        self.color = Mock(limits=[10, 10], refs=[(), ()])
        self.review = Review(self.print, self.color)

    def test_require_appearance_agreement(self):
        for scores in [(1, 0, 1, 0, 0), (0, 1, 1, 0, 0), (1, 1, 1, 0, 2)]:
            self.model.scores.return_value = scores
            self.assertIs(
                self.review.options(self.image, self.prior)["complete"], self.prior
            )
        self.print.options.assert_not_called()

    def test_recover_small_print_only(self):
        r = self.review.options(self.image, self.prior)
        self.assertIs(r["complete"], self.local)
        self.assertIs(r["color"], self.prior)
        for mask in [np.zeros_like(self.prior), self.prior.copy()]:
            self.print.options.return_value = {"complete": mask}
            self.assertIs(
                self.review.options(self.image, self.prior)["complete"], self.prior
            )

    def test_equal_or_empty_strength_keeps_mask(self):
        mask = np.ones((5, 5), bool)
        for k in (0, -1, 1):
            self.assertIs(trim(np.full((5, 5, 3), k), mask), mask)
        empty = ~mask
        self.assertIs(trim(np.zeros((5, 5, 3)), empty), empty)

    @patch("normal_parts.shared_contrast.register")
    @patch("normal_parts.shared_contrast.features")
    def test_restore_with_shift_and_require_neural_support(self, features, register):
        x = np.zeros((20, 20, 3), "f")
        register.return_value = (x, (3, 1))
        self.model.scores.return_value = (1, 1, 1, 2, 0)
        self.color.parts.surrounding.return_value = np.ones((20, 20), bool)
        z = np.ones((20, 20, 9), "f")
        z[3:6, 1:9] *= 5
        features.return_value = z
        response = np.zeros((20, 20))
        self.color.maps.return_value = (None, response)
        self.assertIs(
            self.review.options(self.image, self.prior)["complete"], self.prior
        )
        response[3:11, 1:9] = 1
        result = self.review.options(self.image, self.prior)
        expected = self.prior.copy()
        expected[12:] = False
        np.testing.assert_array_equal(result["complete"], expected)
        self.assertIs(result["print"], self.prior)
        self.assertEqual(self.prior.sum(), 1024)

    def test_missing_prerequisites(self):
        base = Mock()
        base.base.imprint = None
        base.predict.return_value = self.prior
        self.assertIsNone(Review.from_base(base))
        self.assertIs(Inspector(base, None).predict(self.image), self.prior)
