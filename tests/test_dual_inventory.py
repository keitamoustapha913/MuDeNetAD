import unittest

from normal_parts.dual_inventory import select, supported
from normal_parts.dual_inventory_results import compare


class DualTests(unittest.TestCase):
    def setUp(self):
        self.prior = {"x": [10, 1, 1]}
        self.record = {
            "minimum": 0.0,
            "landmarks": 2,
            "axis": {},
            "images": {"x": [10, {"short": [8, 12], "axis": [2, 2]}]},
            "validation": {
                "normal": {"spread": 0.2, "shuffled_spread": 1.8},
                "shuffle": {"spread": 0.6},
            },
        }

    def test_priority(self):
        self.assertEqual(select({"restore", "short", "axis"}, True), "restore")
        rows = compare(self.record, self.prior)
        self.assertEqual(rows["joint"]["x"], [10, 8, 12])
        self.assertEqual(rows["pair"]["x"], [10, 2, 2])
        self.assertEqual(rows["restore"], self.prior)

    def test_pair_can_clear_prior(self):
        self.record["images"]["x"][1].clear()
        self.assertEqual(compare(self.record, self.prior)["joint"]["x"], [10, 0, 0])
        self.record["axis"] = None
        self.assertEqual(compare(self.record, self.prior)["joint"], self.prior)
        self.assertEqual(compare(None, self.prior)["joint"], self.prior)

    def test_controls(self):
        v = self.record["validation"]
        for spread in (0.6, 2):
            v["normal"]["spread"] = spread
            self.assertFalse(supported(v))
        v["normal"]["spread"] = 0.3
        v["normal"]["shuffled_spread"] = 0.2
        self.assertFalse(supported(v))

    def test_bad_evidence(self):
        for change in (
            {"landmarks": 3},
            {"minimum": None},
            {"images": {}},
            {"images": {"x": [10, {"short": [11, 12]}]}},
            {"images": {"x": [9, {}]}},
        ):
            with self.assertRaises(ValueError):
                compare(self.record | change, self.prior)
