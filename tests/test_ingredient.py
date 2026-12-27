import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.ingredient import IngredientCheck, Ingredients
from normal_parts.ingredient_results import augment


class TestIngredient(unittest.TestCase):
    def test_skip_absent_normal_codes(self):
        model = Ingredients.__new__(Ingredients)
        model.low = np.array([[0, 0.2], [0, 0.1]])
        model.high = np.ones((2, 2))
        model.measure = Mock(return_value=np.array([[0, 0.1], [0, 0.025]]))
        ratios, high = model.signals(None)
        np.testing.assert_allclose(ratios, [0.5, 0.25])
        self.assertFalse(high.any())

    def test_spatial_and_surplus_controls(self):
        model = IngredientCheck.__new__(IngredientCheck)
        r = Mock()
        r.mask = np.array([[True, False], [False, False]])
        r.signals.return_value = ([1, 0.3] + [1] * 6, [False] * 8)
        model.regions = [r]
        opts = model.options(np.zeros((8, 8, 3), "uint8"))
        self.assertEqual(opts["coherent_0.5_False"].sum(), 16)
        self.assertNotIn("amount_1_False", opts)
        self.assertNotIn("coherent_0.5_True", opts)

    def test_no_replacement_and_coverage(self):
        old = {"x": {"a": [10, 0, 0], "b": [10, 1, 2]}, "y": {}}
        controls = {"x": {}, "y": None}
        records = {"x": {"images": {k: [10, {"choice": [8, 9]}] for k in ("a", "b")}}}
        new = augment(old, controls, records, "choice")
        self.assertEqual(new["x"]["a"], [10, 8, 9])
        self.assertEqual(new["x"]["b"], old["x"]["b"])
        with self.assertRaises(ValueError):
            augment(old, controls, {}, "choice")

    def test_patch_clustering_preserves_total_mass(self):
        from normal_parts.ingredient import statistics

        mask = np.ones((32, 32), bool)
        a = np.indices(mask.shape)[1] < 16
        b = np.indices(mask.shape).sum(0) % 2 == 0

        def values(z):
            p = np.stack([z[mask], ~z[mask]], axis=1).astype("f")
            return statistics(mask, p, mask[mask])

        solid, mixed = values(a), values(b)
        np.testing.assert_array_equal(solid[0], mixed[0])
        self.assertTrue((solid[1] > mixed[1]).all())
        self.assertTrue((solid[4] > mixed[4]).all())

    def test_existing_warning_takes_precedence(self):
        from normal_parts.ingredient import IngredientInspector

        prior, model = Mock(), Mock()
        inspector = IngredientInspector(prior, model)
        a = np.ones((4, 4), bool)
        prior.predict.return_value = a
        self.assertIs(inspector.predict(None), a)
        model.options.assert_not_called()
        prior.predict.return_value = ~a
        model.options.return_value = {"region_0.5_False": a}
        self.assertIs(inspector.predict(None), a)
