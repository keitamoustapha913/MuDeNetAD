import unittest

import numpy as np

from normal_parts.shared_patchwork import Local, MaterialReview, Palette, Shadow, select


class MaterialTests(unittest.TestCase):
    def test_strongest_connected_component(self):
        field = np.zeros((32, 32), "f")
        field[8:12, 7:11] = 0.75
        field[21, 21] = 1
        peak, core = Local.measure(field, np.ones_like(field, bool))
        self.assertAlmostEqual(peak, 12)
        self.assertEqual(core.sum(), 16)
        self.assertFalse(core[21, 21])

    def test_exclude_neighbors(self):
        field = np.ones((50, 50), "f")
        mask = np.zeros_like(field, bool)
        mask[:, :20] = True
        field[mask] = 0
        self.assertEqual(Palette.measure(field, mask)[0], 0)

    def test_preserve_distributed_warnings(self):
        opts = {"local_0_mid": (2, 1000)}
        self.assertIsNone(select(30000, opts))
        self.assertEqual(select(4000, opts), "local_0_mid")
        opts["local_1_mid"] = (5, 400)
        self.assertIsNone(select(4000, opts))

    def test_shadow_needs_existing_excess(self):
        opts = {"shadow_0_1": (3, 12000)}
        self.assertIsNone(select(0, opts))
        self.assertIsNone(select(14000, opts))
        self.assertEqual(select(40000, opts), "shadow_0_1")

    def test_neutral_input_does_not_activate(self):
        train = np.zeros((5, 64, 80, 3), "B")
        self.assertIsNone(Shadow.learn(train, train, 42))

        class Prior:
            def predict(self, x):
                return x

        mask = np.zeros((64, 80), bool)
        self.assertIs(MaterialReview(Prior(), {}).predict(mask), mask)

    def test_archives_match_policy(self):
        from normal_parts.shared_patchwork_report import report, selected

        for seed in (42, 7):
            r = report(selected(seed))
            self.assertEqual(r["passed"], 12)
            box = r["products"]["breakfast_box"]
            self.assertEqual(box["structural_anomalies"]["overlap"], 52)
            self.assertGreater(box["logical_anomalies"]["pooled"], 80)
            self.assertGreater(box["combined"]["pooled"], 80)
