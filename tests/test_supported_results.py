from unittest import TestCase

from normal_parts.local_trace_results import compare
from normal_parts.supported_results import check


class SupportedTests(TestCase):
    def test_audit_rejects_unrelated_changes(self):
        old = {"x": [5, 2, 10]}
        new = {"x": [5, 0, 0]}
        proposals = {"x": [5, {"3_2": [1, 4], "7_-2": [2, 10]}]}
        self.assertEqual(check(old, new, proposals), ["x"])
        with self.assertRaises(ValueError):
            check(old, {}, proposals)
        proposals["x"][1]["3_2"] = [1, 5]
        with self.assertRaises(ValueError):
            check(old, new, proposals)

    def test_middle_uses_area_only_and_preserves_a_whole_prediction(self):
        from normal_parts.median_inspector import middle, replay

        self.assertEqual(middle([10, 8, 10]), 0)
        self.assertEqual(middle([0, 8, 0]), 0)
        with self.assertRaises(ValueError):
            middle([10, 8])
        records = [{"a": [10, 10, 20]}, {"a": [10, 1, 9]}, {"a": [10, 5, 5]}]
        self.assertEqual(replay(records), records[1])
        records[1]["a"][0] = 11
        with self.assertRaises(ValueError):
            replay(records)

    def test_prediction_returns_median_mask(self):
        from unittest.mock import Mock

        import numpy as np

        from normal_parts.median_inspector import MedianInspector

        models = (Mock(), Mock(), Mock())
        for size, model in zip([7, 3, 4], models, strict=True):
            model.predict.return_value = np.arange(10) < size
        self.assertIs(
            MedianInspector(models).predict(None), models[2].predict.return_value
        )

    def test_unmatched_photos_and_inconsistent_truth_fail(self):
        with self.assertRaises(ValueError):
            compare({"one": [2, 1, 2]}, {})
        with self.assertRaises(ValueError):
            compare({"one": [2, 1, 2]}, {"one": [3, 1, 2]})
        self.assertEqual(
            compare({"one": [2, 1, 2]}, {"one": [2, 0, 0]})["lost"], ["one"]
        )
