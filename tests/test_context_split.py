import unittest

from context_split import partitions
from context_split_report import validate


class SplitTests(unittest.TestCase):
    def test_partition(self):
        for size in (335, 351, 360):
            groups = partitions(list(range(size)))
            self.assertEqual(
                sorted(v for group in groups for v in group), list(range(size))
            )
            self.assertLessEqual(max(map(len, groups)) - min(map(len, groups)), 1)

    def test_verify(self):
        record = [
            20,
            [2] * 6,
            {i: [[{}, {"mean": []}, 2]] * 2 for i in ("1", "3")},
            {"1": None, "3": None},
            [[{"mean": 1}, {"mean": []}, {}]] * 2,
        ]
        validate(record, 12)
        record[-1][0][1]["mean"] = [4]
        with self.assertRaises(ValueError):
            validate(record, 12)
        record[-1][0][1]["mean"] = []
        record[2]["3"][0][1]["mean"] = [0, 0]
        with self.assertRaises(ValueError):
            validate(record, 12)

    def test_archived_decisions(self):
        from context_split_report import results

        rows = list(results())
        self.assertEqual(len({r[:2] for r in rows}), 10)
        self.assertEqual(sum(r[1] == "screw_bag" and len(r) > 4 for r in rows), 8)
