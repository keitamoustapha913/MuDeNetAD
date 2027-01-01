import unittest

from conflict_size_audit import compare


class ConflictSizeTest(unittest.TestCase):
    def test_retains_smaller_alternative_only_in_control(self):
        lines = [
            "p good/0 0 0 0 0 0",
            "p logical_anomalies/0 5 4 5 4 5",
            "p structural_anomalies/0 4 0 1 0 1",
        ]
        data = [
            [
                "p",
                42,
                3,
                2,
                {"logical_anomalies/0": [5, 1, 1], "structural_anomalies/0": [4, 3, 3]},
            ]
        ]
        full, restricted = list(compare(data, lines, 42))
        self.assertIn("logical_anomalies", full[2])
        self.assertEqual(restricted[2], {"structural_anomalies": [0, 0, 1]})
        data[0][-1]["logical_anomalies/0"] = [5, 2, 2]
        with self.assertRaises(ValueError):
            list(compare(data, lines, 42))
