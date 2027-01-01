import unittest

from context_weave_transfer_report import apply


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.prior = {"a": [10, 4, 8], "b": [20, 0, 0], "c": [0, 0, 0]}
        self.a = [3, {"a": [10, 7, 9], "b": [20, 2, 3], "c": [0, 0, 1]}]
        self.b = [3, {"a": [10, 1, 1], "b": [20, 1, 1]}]

    def test_decision_confirmation(self):
        new = apply(self.prior, [self.a, self.b], "replace")
        self.assertEqual(new, {"a": [10, 7, 9], "b": [20, 2, 3], "c": [0, 0, 0]})
        self.assertEqual(self.prior["a"], [10, 4, 8])

    def test_filling_only(self):
        new = apply(self.prior, [self.a, self.b], "empty")
        self.assertEqual(new["a"], self.prior["a"])
        self.assertEqual(new["b"], self.a[1]["b"])

    def test_alone(self):
        self.b[1].pop("a")
        new = apply(self.prior, [self.a, self.b], "alone")
        self.assertEqual(new["a"], [10, 0, 0])

    def test_different_annotations(self):
        for other in (
            [2, {}],
            [3, {"d": [1, 1, 1]}],
            [3, {"a": [9, 1, 1]}],
            [3, {"a": [10, 4, 1]}],
        ):
            with self.assertRaises(ValueError):
                apply(self.prior, [self.a, other], "replace")

    def test_size_control(self):
        self.a[1]["a"] = [10, 1, 2]
        new = apply(self.prior, [self.a, self.b], "size")
        self.assertEqual(new["a"], self.prior["a"])
        self.assertEqual(new["b"], self.a[1]["b"])

    def test_measured_transfer(self):
        from context_weave_transfer_report import results

        for reverse in (False, True):
            rows = list(results(reverse))
            totals = {r[0]: r[2:] for r in rows if r[1] == "all"}
            self.assertEqual(totals["empty"], totals["original"])
            self.assertEqual(totals["alone"][:3], (1, 60, 0))
            self.assertEqual(totals["replace"][:3], (561, 412, 0))
            self.assertIn(("changes", "replace", "pushpins", 30, 0, 30, 14, 5), rows)
