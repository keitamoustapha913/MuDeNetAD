import unittest

from normal_parts.island_refit_results import verify


class TestRefit(unittest.TestCase):
    def test_require_route_policy_and_all_counts(self):
        rows = {"good/001": [0, 0, 1], "structural_anomalies/001": [4, 3, 5]}
        expected = {"peak": rows}
        record = {"peak": {"route": "context", "images": rows.copy()}}
        verify(record, "context", expected)
        with self.assertRaises(ValueError):
            verify({}, "context", expected)
        with self.assertRaises(ValueError):
            verify(record, "mobile", expected)
        for key in rows:
            record["peak"]["images"] = {k: v for k, v in rows.items() if k != key}
            with self.assertRaises(ValueError):
                verify(record, "context", expected)
        record["peak"]["images"] = {**rows, "good/001": [0, 0, 0]}
        with self.assertRaises(ValueError):
            verify(record, "context", expected)
