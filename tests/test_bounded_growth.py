from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from normal_parts.bounded_growth import enclosed
from normal_parts.edge_inspector import EdgeInspector
from normal_parts.outline_edge_results import replay
from normal_parts.outline_edges import refine


class GrowthTests(TestCase):
    def test_spilling_component_rejected_independently(self):
        old = np.zeros((80, 80), bool)
        old[25:55, 25:55] = True
        extra = np.zeros_like(old)
        extra[28:42, 18:25] = True
        extra[28:42, 55:58] = True
        new = enclosed(old, extra, 7)
        self.assertTrue(new[old].all())
        self.assertFalse(new[:, :25].any())
        self.assertTrue(new[28:42, 55:58].all())

    def test_deterministic_color_extension(self):
        image = np.zeros((140, 140, 3), np.uint8)
        image[50:90, 50:90] = 200
        old = np.zeros((140, 140), bool)
        old[52:88, 52:88] = True
        prior = Mock(route="mobile")
        prior.predict.return_value = old
        inspector = EdgeInspector(prior, None)
        np.testing.assert_array_equal(inspector.predict(image), image[:, :, 0] > 0)
        np.testing.assert_array_equal(inspector.predict(image), image[:, :, 0] > 0)
        prior.route = "other"
        self.assertIs(inspector.predict(image), old)

    def test_empty_warning_preserves_fallback(self):
        image = np.zeros((70, 70, 3), np.uint8)
        old = np.zeros((70, 70), bool)
        self.assertIs(refine(image, old, 7), old)
        prior = Mock(route="mobile")
        prior.predict.return_value = old
        net = Mock()
        net.masks.return_value = {"majority_max": ~old}
        self.assertTrue(EdgeInspector(prior, net).predict(image).all())
        with self.assertRaises(ValueError):
            replay(
                {"k": [10, 2, 2]},
                {"k": [10, 0, 0]},
                {"k": {"grow_3": [10, 1, 1]}},
                {"k": {}},
            )

    def test_no_deletion_during_replay(self):
        old = {"k": [10, 4, 8]}
        checks = {
            "k": {
                m: [10, 4, 8]
                for m in (
                    "closed_3",
                    "closed_7",
                    "closed_14",
                    "confirmed_3",
                    "confirmed_7",
                )
            }
        }
        self.assertEqual(replay(old, old, {"k": {}}, checks)["closed_7"], old)
        checks["k"]["closed_7"] = [10, 3, 7]
        with self.assertRaises(ValueError):
            replay(old, old, {"k": {}}, checks)
