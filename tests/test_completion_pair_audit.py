import copy
import unittest

from completion_pair_audit import compare, load


class AuditTest(unittest.TestCase):
    def test_control_mismatch(self):
        rows = load("completion_transfer_results.txt")
        for change in (0, 1, 3):
            paired = copy.deepcopy(rows)
            record = paired[42, "juice_bottle"][1]["core"]
            if change == 3:
                record[3] += 1
            else:
                record[0][change] += 1
            with self.assertRaisesRegex(ValueError, "Control mismatch"):
                compare(rows, paired)
