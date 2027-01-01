import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_quorum import Inspector, Quorum
from normal_parts.shared_tally import Composition


class QuorumTest(unittest.TestCase):
    def setUp(self):
        ref = torch.eye(4)[:, None, :].expand(-1, 1024, -1)
        self.model = Composition(None, None, ref, 0.3, 0.5, False)
        self.image = np.zeros((64, 64, 3), np.uint8)
        self.prior = np.zeros((64, 64), bool)
        self.prior[:2, :2] = True
        self.z = torch.zeros(1, 1024)
        self.z[0, 0] = 0.4
        self.model.fields = Mock(return_value=(self.z, torch.tensor([0.6])))
        self.review = Quorum(self.model, 0.5)

    def test_distance_alone_can_disagree(self):
        options = self.review.options(self.image, self.prior)
        self.assertIs(options["distance"], self.prior)
        self.assertFalse(options["complete"].any())
        self.assertEqual(self.prior.sum(), 4)

    def test_strong_support_preserved(self):
        self.z[0, 0] = 0.9
        options = self.review.options(self.image, self.prior)
        self.assertIs(options["complete"], self.prior)
        self.assertFalse(options["disabled"].any())

    def test_preserve_other_evidence(self):
        self.prior[-1, -1] = True
        for mask in self.review.options(self.image, self.prior).values():
            self.assertIs(mask, self.prior)

    def test_no_pair_or_no_composition(self):
        self.assertIsNone(Quorum.learn(SimpleNamespace(prior=self.model), None))
        self.assertIsNone(Quorum.learn(SimpleNamespace(), object()))
        base = Mock()
        base.predict.return_value = self.prior
        self.assertIs(Inspector(base, None).predict(self.image), self.prior)

    def test_reference_excludes_self(self):
        base = SimpleNamespace(base=SimpleNamespace(prior=self.model))
        result = Quorum.learn(base, object())
        self.assertAlmostEqual(result.distance, 2**0.5, places=5)

    def test_skip_blank_and_global_predictions(self):
        for state in (True, False):
            self.prior.fill(state)
            self.assertIs(
                self.review.options(self.image, self.prior)["complete"], self.prior
            )
        self.model.fields.assert_not_called()
