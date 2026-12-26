from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.component_completion_results import corrected
from normal_parts.shape_remainder import Remainder
from normal_parts.silhouette_inspector import SilhouetteInspector
from normal_parts.tinted_shape import TintedShape, project


class SilhouetteTests(TestCase):
    def test_project_translated_asymmetric_shape(self):
        shape = np.zeros((31, 31), bool)
        shape[10:20, 9:18] = True
        shape[12:15, 18:27] = True
        region = np.zeros((80, 100), bool)
        region[30:61, 10:41] = shape
        score, projected = project(region, shape, shape.astype("f"))
        self.assertAlmostEqual(score, 1, places=5)
        np.testing.assert_array_equal(projected > 0.5, region)

    def test_ambiguous_count_or_multiple_small_parts_abstain(self):
        table = np.zeros(32**3)
        table[-1] = 1
        model = Remainder(
            SimpleNamespace(table=table),
            {"level": 0.5, "count": 2, "area": 100, "low": 80},
        )
        im = np.zeros((40, 40, 3), np.uint8)
        im[:6, :6] = 255
        self.assertEqual(model.masks(im), {})
        im[20:26, 20:26] = 255
        self.assertEqual(model.masks(im), {})
        im[20:30, 20:30] = 255
        with patch("normal_parts.shape_remainder.complete") as complete:
            model.masks(im)
            self.assertEqual(complete.call_args.args[1].sum(), 36)

    def test_other_routes_unchanged(self):
        prior = Mock(route="mobile")
        with patch(
            "normal_parts.silhouette_inspector.ConnectionInspector.learn",
            return_value=prior,
        ):
            model = SilhouetteInspector.learn([], [], 7)
        self.assertEqual(model.route, "mobile")
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_precedence_and_fallback(self):
        prior, tint, rest = Mock(), Mock(), Mock()
        model = SilhouetteInspector(prior, tint, rest)
        tint.masks.return_value = {"distinct_0.6_0.1": "replacement"}
        rest.masks.return_value = {"0.5_deep": "loss"}
        self.assertEqual(model.predict(None), "replacement")
        tint.masks.return_value = {"mostly_0.6_0.1": "ambiguous"}
        self.assertEqual(model.predict(None), "loss")
        rest.masks.return_value = {"0.5_core": "shallow"}
        self.assertIs(model.predict(None), prior.predict.return_value)

    def test_replay_checks_counts_and_coverage(self):
        rows = {"a": [10, 2, 4]}
        for bad in ({}, {"a": [9, {}]}, {"a": [10, {"x": [7, 5]}]}):
            with self.assertRaises(ValueError):
                corrected(rows, [({"images": bad}, "x")])
        stages = [({"images": {"a": [10, {"x": [h, 9]}]}}, "x") for h in (6, 8)]
        self.assertEqual(corrected(rows, stages), {"a": [10, 8, 9]})
        self.assertEqual(rows["a"], [10, 2, 4])

    def test_no_contrast_abstains(self):
        with patch(
            "normal_parts.tinted_shape.canonical",
            return_value=(np.ones((31, 31), bool), np.zeros((31, 31)), 0.5),
        ):
            self.assertIsNone(TintedShape.learn([], [], None, Mock()))
