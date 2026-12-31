import unittest
from unittest.mock import Mock, patch

import numpy as np

from travel_edges import extend
from travel_inspector import TravelInspector
from travel_review import TravelReview


class EdgeTest(unittest.TestCase):
    def test_only_nearby_edges_change(self):
        low, high = extend(np.array([0.02, 0.12]), np.array([0.82, 0.97]), 0.04)
        np.testing.assert_array_equal(low, [0, 0.12])
        np.testing.assert_array_equal(high, [0.82, 1])

    def test_reflection_changes_side(self):
        a, b = np.array([0.15, 0.04]), np.array([0.93, 0.98])
        lo, hi = extend(a, b, 0.05)
        l2, h2 = extend(1 - b, 1 - a, 0.05)
        np.testing.assert_allclose(l2, 1 - hi)
        np.testing.assert_allclose(h2, 1 - lo)

    def test_equal_areas_get_identical_replacement(self):
        image = np.zeros((20, 30, 3), "B")
        a = np.zeros((20, 30), bool)
        a[:10] = True
        b = ~a
        gate = TravelReview(Mock(), None, 0.1, "near")
        gate.support.maps.return_value = {"near": a}
        scene = Mock()
        scene.predict.side_effect = [a, b, b]
        inspector = TravelInspector(scene, gate)
        with patch.object(gate, "occupied", return_value=np.zeros_like(a)):
            np.testing.assert_array_equal(
                inspector.predict(image), inspector.predict(image)
            )
        self.assertIs(TravelInspector(scene, None).predict(image), b)
