import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.component_inspector import ComponentInspector
from normal_parts.component_inspector_results import coverage


class TestComponentInspector(unittest.TestCase):
    def test_fill_only_empty_predictions(self):
        prior, local = Mock(), Mock()
        model = ComponentInspector(prior, local)
        prior.predict.return_value = np.eye(2, dtype=bool)
        self.assertIs(model.predict(None), prior.predict.return_value)
        local.masks.assert_not_called()
        prior.predict.return_value = np.zeros((2, 2), bool)
        local.masks.return_value = {"any_0.5": np.eye(2, dtype=bool)}
        np.testing.assert_array_equal(model.predict(None), np.eye(2, dtype=bool))

    def test_require_exact_product_and_seed_coverage(self):
        base = {"42": {"a": ("context", {}), "b": ("material", {})}}
        coverage(base, {"42": {"a": {}}}, {"context"})
        for invalid in (
            {},
            {"42": {"a": None}},
            {"42": {"b": {}}},
            {"42": {"a": {}, "b": {}}},
        ):
            with self.assertRaises(ValueError):
                coverage(base, invalid, {"context"})
