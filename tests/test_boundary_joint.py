import unittest

from boundary_joint import tables


class JointTest(unittest.TestCase):
    def setUp(self):
        self.lines = ["p logical_anomalies/001 50 14 22 20 24", "p good/001 0 0 0 0 0"]
        self.key = "logical_anomalies/001"
        self.changes = {self.key: [50, 25, 30]}
        self.options = {
            "inventory": [50, 25, 30],
            "trim95": [50, 24, 27],
            "whole": [50, 25, 30],
        }

    def evaluate(self):
        return tables(("p", 42, {self.key: self.options}), self.lines, self.changes)

    def test_inventory_expansion_precedes_boundary_removal(self):
        result = self.evaluate()
        self.assertEqual(result["prior"][self.key], [50, 20, 24])
        self.assertEqual(result["trim95"][self.key], [50, 24, 27])
        self.assertEqual(result["whole"], result["inventory"])
        for records in result.values():
            self.assertEqual(records["good/001"], [0, 0, 0])

    def test_rejects_mismatched_review_and_unpaired_guard(self):
        for method, counts in [
            ("inventory", [50, 20, 24]),
            ("whole", [50, 22, 23]),
            ("trim95", [50, 26, 29]),
            ("trim95", [50, 0, 0]),
        ]:
            with (
                self.subTest(method=method, counts=counts),
                self.assertRaises(ValueError),
            ):
                tables(
                    ("p", 42, {self.key: {**self.options, method: counts}}),
                    self.lines,
                    self.changes,
                )
        self.changes["absent"] = [5, 5, 5]
        with self.assertRaises(ValueError):
            self.evaluate()
