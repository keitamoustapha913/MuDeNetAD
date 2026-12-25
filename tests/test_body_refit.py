import unittest

from normal_parts.body_refit_results import audit


class TestRefit(unittest.TestCase):
    def test_compare_pixels(self):
        old = {
            "good/0": [0, 0, 0],
            "logical_anomalies/0": [5, 4, 4],
            "structural_anomalies/0": [3, 0, 0],
        }
        record = {"route": "mobile", "images": old}
        self.assertEqual(audit(record, record)["changed"], [])

        def check(data):
            return audit({"route": "mobile", "images": data}, record)

        self.assertEqual(check(old | {"good/0": [0, 0, 5]})["changed"], ["good/0"])
        with self.assertRaises(ValueError):
            check({})
        with self.assertRaises(ValueError):
            check(old | {"good/0": [5, 5, 5]})
        with self.assertRaises(ValueError):
            audit(record | {"route": "context"}, record)
