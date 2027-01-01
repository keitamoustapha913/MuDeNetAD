import unittest

import numpy as np

from normal_parts.shared_scatter import ScatterReview, select


class ScatterTests(unittest.TestCase):
    def setUp(self):
        self.opts = {
            "0_a": (0.3, 1000),
            "0_b": (0.3, 1000),
            "0_whole": (0.25, 1000),
            "0_25": (2, 980),
            "0_50": (2, 900),
        }

    def test_require_both_directions_for_expansion(self):
        self.assertEqual(select(550, self.opts), "0_50")
        self.opts["0_b"] = (0, 1000)
        self.assertIsNone(select(550, self.opts))
        self.assertEqual(select(1000, self.opts), "0_50")

    def test_exclude_small_or_absent_material(self):
        self.assertIsNone(select(10, self.opts))
        self.opts["0_50"] = (2, 300)
        self.assertIsNone(select(1000, self.opts))
        del self.opts["0_50"]
        self.assertIsNone(select(1000, self.opts))

    def test_live_selection(self):
        class Prior:
            def predict(self, x):
                return x

        class Model:
            def options(inner, x):
                for key, (ratio, area) in self.opts.items():
                    yield key, (ratio, np.arange(1000) < area)

        model = ScatterReview(Prior(), Model())
        mask = np.arange(1000) < 550
        self.assertEqual(model.predict(mask).sum(), 900)
        self.assertIs(ScatterReview(Prior(), None).predict(mask), mask)

    def test_replay(self):
        from normal_parts.shared_scatter_report import report, selected

        for seed in (42, 7):
            stats = report(selected(seed))
            box = stats["products"]["breakfast_box"]
            self.assertGreater(box["structural_anomalies"]["pooled"], 80)
            self.assertEqual(box["structural_anomalies"]["overlap"], 52)
            self.assertEqual(stats["passed"], 12)
