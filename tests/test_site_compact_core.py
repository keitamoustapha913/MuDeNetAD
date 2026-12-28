import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_compact_core import Interior, interior


class InteriorTest(unittest.TestCase):
    def setUp(self):
        self.x = np.full((8, 2, 24, 24), 0.2, np.float32)
        self.x[:, 0, 3:21, 3:21] = 0.8
        self.x[:, 0, 7:17, 7:17] = 0.2
        self.model = SimpleNamespace(
            population=SimpleNamespace(count=1), pattern=np.zeros((24, 24))
        )
        self.prior = np.ones((64, 64), bool)

    def test_require_enclosed_center_and_negatives(self):
        self.assertIsNone(Interior.fit(self.x, self.x, 2, 7))
        self.assertIsNone(interior(self.x[:, 1:], 1))
        self.x[:, 0, 10:14, :] = 0.2
        self.assertIsNone(interior(self.x, 1))
        self.x[:, 0] = 0.8
        self.x[:, 0, 0] = 0.2
        self.assertIsNone(interior(self.x, 1))

    @patch("normal_parts.site_compact_core.candidates")
    def test_filled_center_and_missing_part(self, candidates):
        state = torch.get_rng_state()
        review = Interior.fit(self.x, self.x, 1, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        local = self.prior.copy()
        local[3:] = False
        self.assertIs(review.predict(self.model, None, local), local)
        candidates.assert_not_called()
        rows = np.array([[[1.0, 32, 32], [0.0, 48, 48]]])
        x = self.x[:1].copy()
        candidates.return_value = (rows, x)
        self.assertIs(review.predict(self.model, None, self.prior), self.prior)
        x[0, 0, review.core] = 1
        result = review.predict(self.model, None, self.prior)
        self.assertTrue(result[32, 32])
        self.assertEqual(result.sum(), review.region.sum())
        x[0, 0] = x[0, 1]
        x[0, 0, review.core] = 1
        self.assertIs(review.predict(self.model, None, self.prior), self.prior)
