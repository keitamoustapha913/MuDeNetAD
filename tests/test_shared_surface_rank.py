import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_surface_rank import Inspector, Rank, candidates, fit


class SurfaceRankTests(unittest.TestCase):
    def setUp(self):
        self.z = np.full((40, 40), -1, "f")
        self.z[5:15, 5:15] = 2
        self.z[8:12, 8:12] = 5
        self.ref = np.zeros_like(self.z), np.ones_like(self.z)
        self.model = Rank(
            Mock(references={0: self.ref}), lambda row: 3.0, {0: [2.0, 1.0]}
        )
        self.blank = np.zeros((100, 100), bool)

    def test_components_are_separate(self):
        self.z[30:35, 30:35] = 3
        (a, first), (b, second) = list(candidates(self.z, self.ref))
        self.assertFalse((a & b).any())
        self.assertGreater(first[0], second[0])
        self.assertEqual(list(candidates(-np.ones_like(self.z), self.ref)), [])

    def options(self):
        with (
            patch(
                "normal_parts.shared_surface_rank.groups",
                return_value=[(0, [(10, 10, 80, None)])],
            ),
            patch("normal_parts.shared_surface_swap.response", return_value=[self.z]),
        ):
            return self.model.options(None, self.blank)

    def test_core_shrinks_outline_without_altering_prior(self):
        result = self.options()
        self.assertFalse(self.blank.any())
        self.assertTrue(result["core"][30, 30])
        self.assertFalse(result["core"][:10].any())
        self.assertTrue((result["core"] <= result["half"]).all())
        self.assertLess(result["core"].sum(), result["both"].sum())

    def test_each_limit_must_be_exceeded(self):
        self.model.limits[0] = [3.0, 1.0]
        result = self.options()
        self.assertFalse(result["core"].any())
        self.assertTrue(result["mass"].any())
        self.model.limits[0] = [2.0, 1e6]
        result = self.options()
        self.assertFalse(result["core"].any())
        self.assertTrue(result["rank"].any())

    def test_unknown_role_is_skipped(self):
        self.model.limits.clear()
        self.assertIs(self.options()["core"], self.blank)

    def test_prior_is_preserved(self):
        self.blank[0, 0] = True
        base = Mock()
        base.predict.return_value = self.blank
        for model in (None, self.model):
            self.assertIs(Inspector(base, model).predict(None), self.blank)

    def test_reproducible_learning_and_constant_feature(self):
        state = torch.get_rng_state()
        scores = [fit([[0, 1], [1, 1]], [[4, 1], [5, 1]], 42) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertGreater(scores[0]([4, 1]), scores[0]([0, 1]))
        self.assertEqual(scores[0]([4, 1]), scores[1]([4, 1]))
