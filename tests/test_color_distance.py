import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.color_distance import (
    ColorCore,
    RepeatedInspector,
    SharedInspector,
    indices,
)
from normal_parts.color_distance_results import alternatives, verify_live


class TestDistance(unittest.TestCase):
    def test_histogram(self):
        image = np.array([[[0, 0, 0], [255, 255, 255], [3, 3, 3], [4, 0, 0]]], np.uint8)
        np.testing.assert_array_equal(indices(image), [[0, 64**3 - 1, 0, 64**2]])

    def test_unseen_color(self):
        train = np.zeros((8, 32, 32, 3), np.uint8)
        detector = ColorCore.learn(train, train)
        self.assertFalse(detector.masks(train[0])["quarter"].any())
        image = train[0].copy()
        image[10:20, 10:20] = 200
        for mask in detector.masks(image).values():
            np.testing.assert_array_equal(mask, image[:, :, 0] > 0)

    @patch("normal_parts.surface_envelope.JointComposition.learn")
    @patch("normal_parts.stable_detail.DetailFallback.learn")
    @patch("normal_parts.color_distance.RepeatedInspector.from_joint")
    def test_route(self, repeated, other, learn):
        for route in ("material", "mobile", "context", "repeated"):
            learn.return_value.composition.route = route
            inspector = SharedInspector.learn(None, None, 42)
            self.assertEqual(inspector.route, route)
            self.assertIs(
                inspector.detector,
                (repeated if route == "repeated" else other).return_value,
            )
        self.assertEqual(learn.call_count, 4)
        self.assertEqual(repeated.call_count, 1)
        self.assertEqual(other.call_count, 3)
        self.assertIs(other.call_args.kwargs["joint"], learn.return_value)

    def test_priority(self):
        joint, surplus, axial, erasure, color = [Mock() for _ in range(5)]
        model = RepeatedInspector(joint, surplus, axial, erasure, color)
        flag = np.eye(2, dtype=bool)
        clear = np.zeros_like(flag)
        joint.composition.predict.return_value = flag
        self.assertIs(model.predict(None), surplus.predict.return_value)
        axial.masks.assert_not_called()
        joint.composition.predict.return_value = clear
        axial.masks.return_value = {"core_1.0": flag}
        self.assertIs(model.predict(None), flag)
        joint.surface.masks.assert_not_called()
        axial.masks.return_value = {}
        joint.surface.masks.return_value = {"global": flag}
        self.assertIs(model.predict(None), flag)
        erasure.masks.assert_not_called()
        joint.surface.masks.return_value = {"global": clear}
        erasure.masks.return_value = {"positive": flag}
        self.assertIs(model.predict(None), flag)
        color.masks.assert_not_called()
        erasure.masks.return_value = {}
        color.masks.return_value = {"quarter": flag}
        self.assertIs(model.predict(None), flag)

    def test_replay(self):
        prior = {"x": [5, 1, 7]}
        empty = {"x": [5, 0, 0]}
        limits = {q: [1, 2, 3] for q in ["0.9", "0.98", "1.0"]}
        wide = {"limits": limits, "images": {"x": [5, {q: [3, 5] for q in limits}]}}
        core = {"limits": limits, "images": {"x": [5, {"quarter": [2, 3]}]}}
        comparisons = alternatives(prior, empty, wide, core)
        self.assertEqual(comparisons["quarter"], prior)
        self.assertEqual(comparisons["replace_quarter"], {"x": [5, 2, 3]})
        core["images"]["x"][1]["half"] = [3, 3]
        with self.assertRaises(ValueError):
            alternatives(prior, empty, wide, core)
        with self.assertRaises(ValueError):
            verify_live({"route": "material", "images": prior}, "repeated", prior)
