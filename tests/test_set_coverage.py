import unittest

from set_coverage import ceiling


class CoverageTest(unittest.TestCase):
    def test_includes_misplaced_alerts_and_removes_healthy_alarms(self):
        val = ceiling(
            {
                "logical": {
                    "actual_pixels": 150,
                    "predicted_pixels": 41,
                    "correct_pixels": 10,
                    "pooled": 2000 / 191,
                    "target": 80,
                },
                "alerts": {
                    "good/0": [0, 0, 10],
                    "logical/1": [80, 10, 20],
                    "logical/2": [20, 0, 11],
                },
            }
        )
        self.assertEqual(val["perfect_on_alerted"], 80)
        self.assertEqual(val["unalerted_pixels"], 50)
        self.assertFalse(val["can_exceed_target"])

    def test_empty_and_incomplete_lists(self):
        summary = {
            "actual_pixels": 10,
            "predicted_pixels": 0,
            "correct_pixels": 0,
            "pooled": 0,
            "target": 80,
        }
        self.assertEqual(
            ceiling({"logical": summary, "alerts": {}})["perfect_on_alerted"], 0
        )
        summary["predicted_pixels"] = 1
        with self.assertRaises(ValueError):
            ceiling({"logical": summary, "alerts": {}})
