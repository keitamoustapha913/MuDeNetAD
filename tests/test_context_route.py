import unittest

import numpy as np

from normal_parts.context_route import preference, supported
from normal_parts.context_route_results import compare


class ContextRouteTests(unittest.TestCase):
    def setUp(self):
        real = {"mean": 0.83, "se": 0.03, "reliable": True, "stats": [0.9, -0.4]}
        control = {"mean": 0.5, "se": 0.05, "reliable": False, "stats": [-0.1, 0.4]}
        self.record = {
            "evidence": [[real, control]],
            "links": [0],
            "span": False,
            "images": {"x": [10, 20, {"path": [8, 12]}], "y": [0, 20, {}]},
        }
        self.prior = {"x": [10, 0, 0], "y": [0, 0, 5]}

    def test_preference_handles_ties(self):
        np.testing.assert_array_equal(preference(np.eye(3)), np.ones(3))
        np.testing.assert_array_equal(preference(np.ones((3, 3))), np.full(3, 0.5))
        np.testing.assert_array_equal(preference(1 - np.eye(3)), np.zeros(3))

    def test_shuffled_control_can_veto(self):
        self.record["evidence"][0][1]["mean"] = 0.8
        self.assertEqual(supported(self.record["evidence"]), [])
        with self.assertRaises(ValueError):
            compare(self.prior, self.record)

    def test_routes_replace_or_fill(self):
        rows = compare(self.prior, self.record)
        self.assertEqual(rows["path"], {"x": [10, 8, 12], "y": [0, 0, 0]})
        self.assertEqual(rows["fill"]["y"], self.prior["y"])
        self.assertEqual(rows["span_only"], self.prior)

    def test_invalid_pixel_union(self):
        self.record["images"]["x"][2]["path"] = [0, 12]
        with self.assertRaises(ValueError):
            compare(self.prior, self.record)
