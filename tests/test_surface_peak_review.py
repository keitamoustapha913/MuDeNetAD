import unittest

import numpy as np

from surface_peak_review import propose, revise


class PeakReviewTest(unittest.TestCase):
    def test_require_two_disconnected_regions_and_finite_frame(self):
        points = np.array([[8, 8], [8, 10], [22, 22]])
        frame = np.array([[0.75, 0, 2], [0, 0.75, 1]])
        shape = (24, 24)
        self.assertIsNone(propose(np.array([1.0, 0.8, 0.4]), points, frame, shape))
        self.assertIsNone(propose(np.zeros(3), points, frame, shape))
        self.assertIsNone(propose(np.ones(3), points, frame * np.nan, shape))
        mask = propose(np.array([1.0, 0.8, 0.5]), points, frame, shape)
        self.assertEqual(mask.sum(), 3)
        self.assertTrue(mask[5, 6] and mask[5, 7] and mask[12, 13])

    def test_preserve_empty_or_larger_alerts(self):
        prior = np.zeros((20, 20), bool)
        candidate = np.eye(20, dtype=bool)
        self.assertIs(revise(prior, candidate), prior)
        prior[:1] = True
        self.assertIs(revise(prior, candidate), prior)
        prior[0, 2:] = False
        self.assertIs(revise(prior, None), prior)
        self.assertIs(revise(prior, candidate), candidate)

    def test_count_replay_matches_area_gate_and_rejects_bad_counts(self):
        from surface_peak_replay import replay

        baseline = {"small": [8, 2, 3], "large": [8, 7, 9], "empty": [8, 0, 0]}
        proposals = {key: [8, 6, 7] for key in baseline}
        revised, changed = replay(baseline, proposals)
        self.assertEqual(list(changed), ["small"])
        self.assertEqual(revised["small"], [8, 6, 7])
        self.assertEqual(baseline["small"], [8, 2, 3])
        for bad in [
            {"small": [7, 6, 7]},
            {"unknown": [8, 6, 7]},
            {"small": [8, 9, 10]},
        ]:
            with self.assertRaises(ValueError):
                replay(baseline, bad)

    def test_require_both_proposals_before_replacing(self):
        from pathlib import Path

        from surface_peak_replay import compare

        root = Path(__file__).resolve().parents[1]
        a, b, both = compare(
            root / "five_fresh_42.txt",
            root / "surface_peak_review_results.txt",
            "breakfast_box",
        )
        self.assertIn("structural_anomalies/053", b["changed"])
        self.assertNotIn("structural_anomalies/053", both["changed"])
        self.assertEqual(list(both["changed"]), ["structural_anomalies/071"])
        self.assertEqual(both["structural"], a["structural"])
        self.assertEqual(both["passed"], 15)
