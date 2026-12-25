import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.partial_erasure import Underweight, restrict, sample
from normal_parts.partial_erasure_results import restricted


class TestErasure(unittest.TestCase):
    def test_erasure(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[42:58, 24:76] = 200
        args = (
            image,
            np.zeros_like(image),
            np.array([50.0, 50.0]),
            np.array([1.0, 0.0]),
            600,
        )
        clean, empty = sample(*args, np.random.default_rng(42), False)
        edited, target = sample(*args, np.random.default_rng(42), True)
        self.assertFalse(empty.any())
        self.assertGreater(target.sum(), 0)
        self.assertTrue((edited[target > 0.5] < clean[target > 0.5]).all())
        self.assertTrue((image[42:58, 24:76] == 200).all())

    def test_restrict(self):
        logits = np.float32([[-1, 0, 1], [2, 3, 4]])
        region = np.array([[1, 1, 1], [1, 1, 0]], bool)
        masks = restrict(logits, np.ones_like(region), region, logits > 1)
        self.assertEqual([m.sum() for m in masks.values()], [5, 3, 3, 2, 1])

    def test_mass_veto(self):
        mass = Mock()
        assignment = Mock()
        mass.assignments = {"learned": assignment}
        mass.features.return_value = (None, None)
        assignment.observe.return_value = (None, np.array([1, 0.8]))
        model = Underweight(Mock(), mass, 0.8)
        self.assertEqual(model.masks(None), {})
        model.model.fields.assert_not_called()

    def test_counts(self):
        prior = {"x": [5, 0, 0], "y": [4, 2, 4]}
        raw = {
            "limits": {},
            "images": {"x": [5, {"0.9": [3, 7]}], "y": [4, {"0.9": [2, 4]}]},
        }
        data = {
            "limits": {},
            "limit": 0.8,
            "images": {
                "x": [5, {"region": [3, 6], "positive": [2, 3]}],
                "y": [4, {"region": [2, 3]}],
            },
        }
        out = restricted(prior, raw, data)
        self.assertEqual(out["region"]["x"], [5, 3, 6])
        self.assertEqual(out["region"]["y"], prior["y"])
        data["images"]["x"][1]["two"] = [2, 2]
        with self.assertRaises(ValueError):
            restricted(prior, raw, data)

    def test_existing_decisions_and_abstention(self):
        from normal_parts.partial_erasure import ErasureFallback

        prior = Mock()
        visible = np.eye(4, dtype=bool)
        prior.predict.return_value = visible
        detector = Mock()
        model = ErasureFallback(prior, detector)
        self.assertIs(model.predict(None), visible)
        detector.masks.assert_not_called()
        empty = np.zeros_like(visible)
        prior.predict.return_value = empty
        detector.masks.return_value = {}
        self.assertIs(model.predict(None), empty)
        detector.masks.return_value = {"positive": visible}
        self.assertIs(model.predict(None), visible)
        self.assertIs(ErasureFallback(prior, None).predict(None), empty)

    def test_refit_requires_exact_counts_and_routing(self):
        from normal_parts.partial_erasure_results import verify_refit

        base = {
            "active": False,
            "support": 0,
            "route": "repeated",
            "images": {"a": [4, 0, 0]},
        }
        expected = {"a": [4, 2, 3]}
        actual = {**base, "images": expected}
        verify_refit(actual, base, expected)
        for changed in (
            {"route": "mobile"},
            {"active": True},
            {"support": 1},
            {"images": {"a": [4, 2, 4]}},
            {"images": {}},
            {"images": {**expected, "b": [0, 0, 0]}},
        ):
            with self.assertRaises(ValueError):
                verify_refit({**actual, **changed}, base, expected)
