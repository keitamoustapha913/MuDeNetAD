import unittest
from unittest.mock import Mock

import numpy as np

from forecast_live import Comparison


class ComparisonTest(unittest.TestCase):
    def test_equal_counts_are_insufficient(self):
        review, edges = Mock(), Mock()
        im = np.zeros((5, 5, 3), "B")
        a = np.eye(5, dtype=bool)
        review.occupied.return_value = np.zeros_like(a)
        edges.maps.return_value = {"near": a}
        review.options.return_value = {"network": a, "adjusted": a[::-1]}
        model = Comparison(review, edges)
        with self.assertRaisesRegex(ValueError, "boundaries differ"):
            model.predict(im, a)
        review.options.return_value = {"network": a, "adjusted": a.copy()}
        self.assertIs(model.predict(im, a), a)
        review.options.return_value = {}
        self.assertIs(model.predict(im, a), a)
