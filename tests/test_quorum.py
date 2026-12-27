import unittest

import numpy as np

from normal_parts.exemplar import calibrate
from normal_parts.quorum import choose, margin_for, predict, shared_margin


class QuorumTest(unittest.TestCase):
    def test_entire_photo_excluded(self):
        groups = [
            [[1, 9, 1, 9, 1], [1, 8, 1, 8, 1]],
            [[1, 3, 1, 3, 1]],
            [[1, 1, 1, 1, 1]],
        ]
        self.assertEqual(margin_for(groups), 3.0)
        groups[0][0][-1] = 0
        self.assertAlmostEqual(margin_for(groups), 8 / 3)
        self.assertAlmostEqual(shared_margin([groups, groups[::-1]]), 8 / 3)

    def test_matches_brute_force(self):
        rng = np.random.default_rng(42)
        groups = [rng.uniform(0.1, 1, (i % 5 + 1, 5)).tolist() for i in range(19)]
        expected = 1.0
        for i, g in enumerate(groups):
            cut = calibrate(groups[:i] + groups[i + 1 :])
            for x in g:
                if x[4] >= 0.5:
                    expected = max(expected, x[1] / cut[1], x[3] / cut[3])
        self.assertAlmostEqual(margin_for(groups), expected)

    def test_ties_empty_and_insufficient(self):
        row = [1, 1, 1, 1, 0.5]
        self.assertEqual(margin_for([[], [row], [row]]), 1)
        for groups in ([[row]], [[], [row]], [[], []]):
            with self.assertRaises(ValueError):
                margin_for(groups)
        cuts = [np.ones(4)] * 2
        self.assertIsNone(choose([[row], [row]], cuts, 1))
        self.assertEqual(choose([[row], [row]], cuts, 0.8), (0, 0))
        self.assertIsNone(choose([[], []], cuts, 1))

    def test_agreement_and_stronger_scan(self):
        groups = [[[1, 1.5, 1, 1.5, 0.7]], [[1, 9, 1, 9, 0.49], [1, 1, 1, 2, 0.6]]]
        self.assertEqual(choose(groups, [np.ones(4)] * 2, 1.4), (1, 1))
        prior = np.ones((4, 4), bool)
        self.assertIs(predict([], 1.4, None, prior), prior)

    def test_guard_does_not_silence_heldout_outlier(self):
        from normal_parts.quorum import robust_margin

        a = [[[1, 4, 1, 6, 0.5]], [[1, 2, 1, 2, 0.5]]]
        b = [[[1, 1, 1, 1, 0.5]], [[1, 1, 1, 1, 0.5]]]
        self.assertEqual(robust_margin([a, b, b, b]), 3.0)

    def test_archive_matches_single_start(self):
        from normal_parts.exemplar_results import joint_replay
        from normal_parts.quorum_results import (
            ARCHIVE,
            FIRST,
            ORIGINAL,
            PARTNERS,
            before,
            margin,
            misses,
            read,
            replay,
        )

        extra, first, ref = map(read, (ARCHIVE, FIRST, ORIGINAL))
        shared = []
        for seed, partner in PARTNERS.items():
            rows = before(seed)
            old = replay(rows, ref[seed], [first[seed]], 1.4)
            self.assertEqual(old, joint_replay(rows, ref[seed], first[seed]))
            shared.append(misses(old))
            pair = [first[seed], extra[partner]]
            self.assertEqual(margin(pair), max(margin([r]) for r in pair))
            revised = replay(rows, ref[seed], pair, margin(pair))
            for n, d in rows.items():
                for k, v in d.items():
                    if v[2]:
                        self.assertEqual(revised[n][k], v)
        self.assertEqual(len(shared[0] & shared[1]), 45)

    def test_retained_margin_preserves_or_improves_each_run(self):
        from normal_parts.exemplar_results import current as old
        from normal_parts.five_product_audit import audit
        from normal_parts.quorum_results import current

        for s in ("42", "7"):
            original = old(s)
            new = current(s)
            changes = [
                (v, new[n][k])
                for n, d in original.items()
                for k, v in d.items()
                if new[n][k] != v
            ]
            self.assertEqual(len(changes), int(s == "7"))
            for a, b in changes:
                self.assertEqual(a[2], 0)
                self.assertGreater(b[1], 0)
            for n, g, v in audit(new):
                self.assertTrue(v[-1])
                if n == "all" and g == "structural_anomalies":
                    self.assertEqual(v[2:4], (48, 2))
