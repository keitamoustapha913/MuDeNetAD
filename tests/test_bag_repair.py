import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from normal_parts.bag_repair import evidence, repair


def optimum(cost):
    return cost[linear_sum_assignment(cost)].sum()


class RepairTest(unittest.TestCase):
    def assert_matches_full_solve(self, cost, alternate):
        original, gains = repair(cost, alternate)
        total = optimum(cost)
        self.assertAlmostEqual(original.sum(), total)
        for i in range(len(cost)):
            edited = cost.copy()
            edited[i] = alternate[i]
            self.assertAlmostEqual(gains[i], total - optimum(edited), places=8)

    def test_exact_on_arbitrary_replacements(self):
        rng = np.random.default_rng(42)
        for n in (1, 4, 12, 32):
            for _ in range(8):
                self.assert_matches_full_solve(
                    rng.exponential(size=(n, n)), rng.exponential(size=(n, n))
                )

    def test_tied_and_repeated_parts(self):
        rng = np.random.default_rng(7)
        for n in (5, 8, 16):
            for _ in range(8):
                self.assert_matches_full_solve(
                    rng.integers(0, 4, (n, n)), rng.integers(0, 4, (n, n))
                )

    def test_grid_size_used_by_benchmark(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(2, 256, 6))
        self.assert_matches_full_solve(
            cdist(x, y, "sqeuclidean"), cdist(y, y, "sqeuclidean")
        )

    def test_wrong_assignment_can_hide_changed_location(self):
        normal = np.array([[0], [1], [2], [3]])
        observed = normal.copy()
        observed[0] = 4
        original, gains = repair(
            cdist(observed, normal, "sqeuclidean"), cdist(normal, normal, "sqeuclidean")
        )
        self.assertEqual(original[0], 1)
        self.assertAlmostEqual(gains[0], 4)
        np.testing.assert_allclose(gains[1:], 0, atol=1e-10)

    def test_no_change(self):
        a = np.random.default_rng(7).uniform(size=(12, 12))
        np.testing.assert_allclose(repair(a, a)[1], 0, atol=1e-9)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            repair(np.ones((4, 5)), np.ones((4, 5)))

    def test_identical_reference(self):
        x = np.random.default_rng(7).uniform(size=(8, 4, 4, 6)).astype("f")
        np.testing.assert_allclose(evidence(x, x), 0, atol=1e-9)

    def test_roundoff_in_equivalent_assignments(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            a, b = rng.normal(size=(2, 16, 6))
            y = b[rng.integers(16, size=32)]
            x = a[rng.integers(16, size=32)]
            self.assert_matches_full_solve(
                cdist(x, y, "sqeuclidean"), cdist(y, y, "sqeuclidean")
            )

    def test_reference_excludes_query_cell(self):
        from normal_parts.bag_mosaic import reference

        rng = np.random.default_rng(42)
        bank = rng.normal(size=(12, 16, 6)).astype("f")
        q = bank[0].copy()
        expected = reference(bank, q, (4, 4))
        for index in range(16):
            changed = q.copy()
            changed[index] += 100
            np.testing.assert_array_equal(
                reference(bank, changed, (4, 4))[index], expected[index]
            )

    def test_probe_matches_original_after_unrelated_movement(self):
        from normal_parts.bag_flow import Inventory
        from normal_parts.bag_repair_probe import trial

        rng = np.random.default_rng(42)
        x = rng.normal(size=(10, 6, 6, 6)).astype("f")
        result = trial(Inventory.fit(x), rng, 12)
        self.assertEqual(result[0][2], 10)

    def test_recorded_gain_over_fixed_at_both_seeds(self):
        import json
        import lzma
        from pathlib import Path

        from normal_parts.bag_repair_results import audit

        with lzma.open("normal_parts_bag_repair_exact.xz", "rt") as f:
            rows = json.load(f)
        baseline = json.loads(Path("normal_parts_bag_shift_full.json").read_text())
        self.assertEqual(len(audit(rows, baseline)), 16)
        for group in rows.values():
            for seed in ("42", "7"):
                self.assertGreater(
                    group["gain" + seed]["metrics"]["logical_anomalies"]["mean"],
                    group["fixed" + seed]["metrics"]["logical_anomalies"]["mean"],
                )

    def test_large_reference_bank_matches_manual_neighborhood(self):
        from normal_parts.bag_mosaic import reference

        rng = np.random.default_rng(42)
        bank = rng.normal(size=(191, 16, 6)).astype("f")
        q = rng.normal(size=(16, 6)).astype("f")
        idx = [0, 1, 2, 4, 6, 8, 9, 10]
        err = ((bank[:, idx] - q[idx]) ** 2).sum((1, 2))
        expected = bank[err.argsort()[:5], 5].mean(0)
        np.testing.assert_allclose(reference(bank, q, (4, 4))[5], expected, atol=1e-6)

    def test_reference_comparison_preserves_inventory_alarm(self):
        import json
        import lzma

        from normal_parts.bag_flow_results import summarize

        with lzma.open("normal_parts_bag_mosaic.xz", "rt") as f:
            mosaic = json.load(f)
        with lzma.open("normal_parts_bag_repair_exact.xz", "rt") as f:
            rows = json.load(f)
        self.assertEqual(len(list(summarize(mosaic))), 9)
        for n, d in mosaic.items():
            for record in d.values():
                self.assertEqual(record["auc"], rows[n]["fixed42"]["auc"])
                self.assertEqual(
                    record["metrics"]["clean"], rows[n]["fixed42"]["metrics"]["clean"]
                )
