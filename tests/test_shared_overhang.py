import unittest

from normal_parts.shared_dimming import select as dark
from normal_parts.shared_overhang import select


class OverhangTests(unittest.TestCase):
    def test_require_existing_warning(self):
        opts = {"95": (2, 400)}
        self.assertIsNone(select(0, opts))
        self.assertEqual(select(1, opts), "95")

    def test_dark_patch_needs_agreement(self):
        opts = {"2_0_0": (1.3, 300), "2_0_1": (1.3, 180), "3_0_0": (1.02, 120)}
        self.assertIsNone(dark(1000, opts))
        opts["6_0_0"] = (1.03, 160)
        self.assertIsNone(dark(500, opts))
        self.assertEqual(dark(1000, opts), "2_0_1")

    def test_replay_material_changes(self):
        from normal_parts.shared_overhang_report import apply, data, metrics, report

        for seed, score in [(42, 84.641), (7, 82.039)]:
            b, p, r = data(seed)
            chosen = apply(b, p, r, select)
            self.assertEqual(metrics(report(chosen)["products"][p])[3], score)
            self.assertEqual(
                [k for k, v in chosen[p].items() if v != b[p][k]],
                ["structural_anomalies/024"],
            )
            self.assertEqual(
                chosen[p]["structural_anomalies/024"], [28275, 24025, 27145]
            )
