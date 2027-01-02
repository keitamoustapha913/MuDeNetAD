import unittest

from normal_parts.shared_count_route import changes, first, route


class CountRouteTests(unittest.TestCase):
    def setUp(self):
        self.regional = [
            ("good", 0, 0, 0),
            ("logical_anomalies", 10, 0, 0),
            ("logical_anomalies", 20, 8, 12),
            ("structural_anomalies", 3, 2, 2),
        ]
        self.parts = [
            ("good", 0, 0, 2),
            ("logical_anomalies", 10, 6, 9),
            ("logical_anomalies", 20, 0, 8),
            ("structural_anomalies", 3, 0, 0),
        ]

    def test_priority_ignores_true_overlap(self):
        self.assertEqual(first(self.parts[2], self.regional[2]), self.parts[2])
        result = route(self.regional, {"complete": self.parts})
        self.assertEqual(result["inventory_first"][2], self.parts[2])
        self.assertEqual(result["regional_first"][2], self.regional[2])
        self.assertEqual(result["inventory_first"][3], self.regional[3])
        self.assertEqual(result["regional_first"][1], self.parts[1])

    def test_inactive_preserves_regional(self):
        result = route(self.regional, None)
        self.assertEqual(result["inventory_first"], self.regional)

    def test_gains_losses_and_false_alarms_separate(self):
        self.assertEqual(changes(self.regional, self.parts), (1, 1, 10, 6, 1, 1))

    def test_different_photo_order_fails(self):
        with self.assertRaises(ValueError):
            route(self.regional, {"complete": self.parts[::-1]})
        with self.assertRaises(ValueError):
            route(self.regional, {"complete": self.parts[:-1]})
