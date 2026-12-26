import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.protected_growth import ProtectedGrowth
from normal_parts.protected_results import replay


class ProtectedTests(unittest.TestCase):
    def test_expansion_is_preserved(self):
        prior = Mock()
        original = np.array([[True, False]])
        prior.prior.predict.return_value = original
        prior.refine.return_value = ~np.zeros_like(original)
        model = ProtectedGrowth(prior, None)
        self.assertTrue(model.predict(None).all())
        prior.refine.return_value = original.copy()
        np.testing.assert_array_equal(model.predict(None), original)

    def test_replay_checks_direction(self):
        old = {"a": [4, 2, 2], "b": [4, 2, 3]}
        expanded = old | {"a": [4, 3, 4]}
        trimmed = old | {"b": [4, 2, 2]}
        self.assertEqual(
            replay(old, expanded, trimmed), {"a": [4, 3, 4], "b": [4, 2, 2]}
        )
        with self.assertRaises(ValueError):
            replay(old, expanded, {"a": [4, 4, 4], "b": [4, 2, 2]})
