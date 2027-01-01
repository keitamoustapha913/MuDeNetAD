import unittest

import numpy as np

from normal_parts.shared_blend import pair_features


class TestBlend(unittest.TestCase):
    def test_native_first_on_both_sides(self):
        regions = [np.array([[True, False]]), np.array([[False, True]])]
        p = np.array([[[0, 0.95, 0.05], [0, 0.1, 0.9]]])
        result = pair_features(p, regions, [(0, 1)])
        np.testing.assert_allclose(result, [[[0.95, 0.05], [0.9, 0.1]]])
        np.testing.assert_allclose(pair_features(p, regions, [(1, 0)]), result[:, ::-1])

    def test_require_evidence_on_both_sides(self):
        from normal_parts.shared_blend import shared_coverage

        a = np.array([[True, True, False, False]])
        b = ~a
        self.assertEqual(shared_coverage(a, [a, b], a | b), 0)
        self.assertEqual(
            shared_coverage(np.array([[True, False, True, True]]), [a, b], a | b), 0.5
        )

    def test_texture_reaches_more_damage_at_both_seeds(self):
        from normal_parts.shared_blend_report import metrics, read, report, review

        for seed in (42, 7):
            base, cases = read(seed)
            revised = review(base, cases, "joint5", "rough", "empty")
            for p in base:
                if p != "breakfast_box":
                    self.assertEqual(base[p], revised[p])
            before, after = [
                metrics(report(data)["products"]["breakfast_box"])
                for data in (base, revised)
            ]
            self.assertGreater(after[0], 80)
            self.assertEqual(after[5], 46)
            for i in (3, 4, 5, 6):
                self.assertGreater(after[i], before[i])
