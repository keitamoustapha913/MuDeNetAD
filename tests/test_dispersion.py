import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.dispersion import Split, choose, spill, split_score


class BoundaryTest(unittest.TestCase):
    def test_split_both_axes(self):
        a = np.zeros((20, 30), "f")
        a[:8] = 1
        for axis, m in enumerate([a, a.T]):
            self.assertEqual(split_score(m, m >= 0, axis), (8, 0))

    def test_mixed_material(self):
        a = np.indices((20, 30)).sum(0) % 2
        _, error = split_score(a, a >= 0, 0)
        self.assertAlmostEqual(error, 0.5)

    def test_shift_and_empty(self):
        first = np.indices((40, 30))[0] < 20
        model = Mock(masks=[~first, first])
        region = Split(model, [0, 1])
        self.assertEqual(region.ids, [1, 0])
        region.limits = np.array([[19, 0, 0.9, 0.45], [21, 0.02, 1, 0.55]])
        shifted = np.indices(first.shape)[0] < 12
        p = np.stack([~shifted, shifted], 2).astype("f")
        out = region.options(p, np.ones_like(first))
        np.testing.assert_array_equal(out["extend"], first ^ shifted)
        self.assertFalse(region.options(p, np.zeros_like(first)))

    def test_only_largest_spill(self):
        m = np.zeros((24, 32), bool)
        m[3:9, 4:7] = True
        outside = m.copy()
        outside[13, 2] = True
        outside[15:, 12:] = True
        support = np.zeros_like(m)
        support[15:, 12:] = True
        np.testing.assert_array_equal(spill(outside, support), m)
        self.assertFalse(spill(support, support).any())

    def test_ambiguous_size_abstains(self):
        self.assertIsNone(choose({"areas": [5, 5]}, 5, [], {}, "local"))


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.report = {
            "areas": [20, 30, 40],
            "parents": [0, 1, 1],
            "ordinary": [0.7, 0.7, 0.95],
            "limits": [4, 5],
        }

    def test_spill_preserves_existing_inventory(self):
        self.assertIsNone(
            choose(self.report, 18, [1, 1], {"spill": [0, 7]}, "balanced")
        )
        self.assertEqual(
            choose(self.report, 100, [1, 1], {"spill": [0, 7]}, "balanced"), "spill"
        )

    def test_silent_regional_peak(self):
        self.assertIsNone(choose(self.report, 0, [8, 5], {}, "balanced"))
        self.assertEqual(choose(self.report, 0, [8, 6], {}, "balanced"), "local_1_0.0")

    def test_select_without_truth_counts(self):
        from normal_parts.dispersion import DispersionInspector

        prior, model = Mock(), Mock()
        prior.predict.return_value = np.ones((4, 10), bool)
        model.report.return_value = self.report
        patch = np.eye(4, 10, dtype=bool)
        model.options.return_value = (
            [0, 5],
            {"mixed": prior.predict.return_value, "local_1_0.0": patch},
        )
        view = DispersionInspector(prior, model)
        np.testing.assert_array_equal(view.predict(None), patch)
        self.assertIs(
            DispersionInspector.learn(prior, None, None, None, 7).predict(None),
            prior.predict.return_value,
        )
