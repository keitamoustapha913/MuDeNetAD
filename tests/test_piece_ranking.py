import unittest

import numpy as np

from piece_ranking import best_prefix, diagnostic


class RankingTests(unittest.TestCase):
    def test_tied_pieces_cannot_be_separated(self):
        area = np.array([5, 15, 20])
        hits = np.array([5, 0, 0])
        self.assertEqual(best_prefix(area, hits, np.array([1.0, 1.0, 0.0])), 40)
        self.assertEqual(best_prefix(area, hits, np.array([2.0, 1.0, 0.0])), 100)

    def test_all_thresholds_against_brute_force(self):
        rng = np.random.default_rng(42)
        for _ in range(15):
            area = rng.integers(2, 20, 40)
            hits = rng.integers(0, area)
            scores = rng.integers(-4, 5, 40)
            expected = max(
                200 * hits[scores >= s].sum() / (hits.sum() + area[scores >= s].sum())
                for s in scores
            )
            self.assertAlmostEqual(best_prefix(area, hits, scores), expected)

    def test_correct_ranking_matches_oracle(self):
        ids = np.array([[0, 1], [2, 3]], np.int32)
        truth = np.zeros((10, 10), bool)
        truth[5:, 5:] = True
        values = diagnostic(ids, truth, {"model": np.arange(4)})
        self.assertEqual(values, {"model": 100, "oracle": 100})

    def test_audit_checks_shape_ceiling_and_all_images(self):
        from piece_ranking_audit import summarize

        expected = {
            g + "/0": [[[10, 40]]]
            for g in ["logical_anomalies", "structural_anomalies"]
        }
        records = {
            k: {
                "any_geometry": 30,
                "any_neighbors": 10,
                "matched_geometry": 20,
                "matched_neighbors": 33,
                "residual": 35,
                "oracle": 40,
            }
            for k in expected
        }
        self.assertEqual(
            summarize(records, expected)["logical_anomalies"]["oracle"], 40
        )
        records["logical_anomalies/0"]["residual"] = 45
        with self.assertRaises(ValueError):
            summarize(records, expected)
        del records["logical_anomalies/0"]
        with self.assertRaises(ValueError):
            summarize(records, expected)
