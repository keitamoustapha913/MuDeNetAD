import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.separate_body import BodyAwareComposition, clear


class TestSeparateBody(unittest.TestCase):
    def test_trace_stops_at_gap(self):
        field = np.zeros((80, 120), np.float32)
        field[20, 10:40] = 1
        field[20, 70:90] = 1
        line = np.stack([np.arange(100) * 2, np.full(100, 40)], -1)
        result = clear(field, [[20, 40]], line[None, None], 10)
        self.assertLess(result[20, 25], 0)
        self.assertEqual(result[20, 80], 1)
        self.assertEqual(field[20, 25], 1)

    def test_priority(self):
        joint = Mock()
        body = Mock(low=10, high=40)
        detector = BodyAwareComposition(joint, body)
        model = joint.composition.model
        model.minimum = 1
        model.detector.locate.return_value = np.zeros((3, 2)), np.array([3, 0.5, 0])
        image = np.zeros((80, 120, 3), np.uint8)
        mask = image[:, :, 0] == 0
        model.compact.predict.return_value = mask
        self.assertIs(detector.predict(image), mask)
        body.inspect.assert_not_called()
        model.compact.predict.return_value = ~mask
        body.inspect.return_value = 25, None
        joint.predict.return_value = mask
        self.assertIs(detector.predict(image), mask)
        body.inspect.return_value = 26, np.array([[30, 40], [70, 40]])
        body.body.radius = 10
        joint.surface.masks.return_value = {"global": ~mask}
        self.assertTrue(detector.predict(image)[40, 20])
        joint.surface.masks.return_value = {"global": mask}
        self.assertIs(detector.predict(image), mask)

    def test_compact_alarm_preserves_prior_counts(self):
        from normal_parts.separate_body_results import compare

        prior = {"x": [30, 25, 40]}
        trigger = {
            "minimum": 2,
            "limits": {"intact": [1, 4]},
            "images": {"x": [30, 1, {"intact": [2, 0, 1]}]},
        }
        signals = {"x": [30, {"global": [7, 10]}]}
        body = {
            "minimum": 2,
            "limits": [3, 9],
            "images": {"x": [30, 8, 2, 12, [[0, 0], [12, 3]]]},
        }
        result = compare(prior, trigger, signals, body, body, {"x": 40})
        self.assertEqual(result["separated_surface"], prior)
        result = compare(prior, trigger, signals, body, body, {"x": 0})
        self.assertEqual(result["separated_surface"]["x"], [30, 7, 10])
        with self.assertRaises(ValueError):
            compare(prior, trigger, signals, body, body, {"x": 39})
