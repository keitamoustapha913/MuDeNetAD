import copy
import unittest

from completion_control_audit import audit


class ControlTest(unittest.TestCase):
    def test_require_matched_runs_and_proposals(self):
        group = [1, {"prior": 60, "dilate": 65, "half": 77}]
        data = {str(i): {"partial": group, "complete": group} for i in range(5)}
        lines = {k: [60, 65, 68, 64] for k in data}
        reference = [(s, p, v) for s in [42, 7] for p, v in data.items()]
        rows = [
            (s, b, copy.deepcopy(data), copy.deepcopy(lines))
            for s in [42, 7]
            for b in [True, False]
        ]
        self.assertEqual(len(list(audit(rows, reference))), 4)
        with self.assertRaisesRegex(ValueError, "Incomplete controls"):
            list(audit(rows[:-1], reference))
        rows[0][3]["0"][0] = 30
        with self.assertRaisesRegex(ValueError, "stroke prompts"):
            list(audit(rows, reference))
        rows[0][3]["0"][0] = 60
        rows[0][2]["0"]["partial"][1]["dilate"] = 0
        with self.assertRaisesRegex(ValueError, "ellipse prompts"):
            list(audit(rows, reference))
