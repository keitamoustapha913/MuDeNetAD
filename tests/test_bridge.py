import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.bridge import BridgeInspector, correspondence, discover, endpoints
from normal_parts.bridge_results import apply


class TestBridge(unittest.TestCase):
    def test_reverse_mapping(self):
        points = np.array([[0.2, 0.8], [0.5, 0.5], [0.8, 0.2]] * 40)
        rng = np.random.default_rng(42)
        centers = correspondence(points + rng.normal(0, 0.01, points.shape), 42)
        np.testing.assert_allclose(centers, points[:3], atol=0.01)

    def test_reject_independent(self):
        points = np.array([[a, b] for a in (0.2, 0.8) for b in (0.2, 0.8)] * 30)
        rng = np.random.default_rng(42)
        self.assertIsNone(
            correspondence(points + rng.normal(0, 0.01, points.shape), 42)
        )

    def test_broken_link(self):
        x = np.zeros((20, 40), bool)
        x[7:10, 5:] = True
        self.assertIsNone(endpoints(x, 4))
        x[3:6, :5] = True
        np.testing.assert_array_equal(endpoints(x, 4), [4, 8])

    def test_inference(self):
        prior, model = Mock(), Mock()
        inspector = BridgeInspector(prior, model)
        model.options.return_value = {}
        self.assertIs(inspector.predict(None), prior.predict.return_value)
        model.options.return_value = {"position": "local"}
        self.assertEqual(inspector.predict(None), "local")

    def test_empty(self):
        self.assertIsNone(discover(np.zeros((10, 80, 120, 3), "uint8")))

    def test_replay(self):
        old = {"x": {"a": [10, 5, 50]}, "y": {}}
        r = {"x": {"images": {"a": [10, {"type": [8, 9]}]}}, "y": None}
        self.assertEqual(apply(old, r, "all")["x"]["a"], [10, 8, 9])
        self.assertEqual(apply(old, r, "position"), old)
        r["x"]["images"].clear()
        with self.assertRaises(ValueError):
            apply(old, r, "all")
