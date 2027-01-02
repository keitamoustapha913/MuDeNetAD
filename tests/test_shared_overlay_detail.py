import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_overlay_detail as study


class DetailTest(unittest.TestCase):
    def test_training_preserves_calibration_examples(self):
        maps = np.ones((2, 40, 40), "f")
        targets = np.ones((2, 80, 80), bool)
        with patch.object(
            study.base,
            "simulated",
            side_effect=[(maps, targets), (np.zeros((6, 40, 40), "f"), None)],
        ) as simulate:
            first, expanded, truth = study.variants(None, [1, 2], 7)
        self.assertIs(first, maps)
        self.assertIs(truth, targets)
        self.assertEqual(expanded.shape, (8, 40, 40))
        np.testing.assert_array_equal(expanded[:2], first)
        self.assertFalse(expanded[2:].any())
        self.assertEqual(simulate.call_args_list[1].args, (None, [1, 2] * 3, 5007))

    def test_detail_preserves_within_cell_position(self):
        x = torch.zeros(2, 1, 40, 40)
        x[0, 0, 0, 0] = 1
        x[1, 0, 3, 3] = 1
        coarse = torch.nn.AvgPool2d(4)(x)
        self.assertTrue(torch.equal(*coarse))
        a = np.zeros((4, 40, 40), "f")
        b = a.copy()
        b[:, :, 18:22] = 5
        net = study.base.train(a, b, 42, grid=14)
        fine = net[0](x)
        self.assertEqual(fine.shape[-2:], (14, 14))
        self.assertFalse(torch.equal(*fine))
        self.assertGreater(
            study.base.score(net, b).min(), study.base.score(net, a).max()
        )

    def test_healthy_maximum_is_strict(self):
        vote = study.Vote([], 2)
        with patch.object(study.base, "review", return_value=np.array([1.0, 2.0, 3.0])):
            np.testing.assert_array_equal(vote.accept(None), [False, False, True])

    def test_controls_share_outline_and_do_not_affect_inference(self):
        a = np.zeros((2, 40, 40), "f")
        b = np.ones_like(a)
        c = np.ones((8, 40, 40), "f")
        calls = []

        def fit(healthy, edited, seed, grid):
            calls.append((len(edited), grid))
            return study.Vote([], 0 if len(edited) == 8 and grid == 14 else 2)

        with (
            patch.object(study.base, "scores", return_value=a),
            patch.object(
                study, "variants", return_value=(b, c, np.ones((2, 80, 80), bool))
            ),
            patch.object(study.Vote, "learn", side_effect=fit),
            patch.object(study.base, "review", return_value=np.array([1.0, 0.0])),
        ):
            normal = study.Check.fit_reviewers([], None, [], [], 42)
            self.assertEqual(calls, [(8, 14)])
            comparison = study.Comparison.fit_reviewers([], None, [], [], 42)
            self.assertEqual(calls[1:], [(2, 10), (8, 10), (2, 14), (8, 14)])
            for check in [normal, comparison]:
                first, second = check.decisions(b)
                self.assertEqual(list(dict(check.patches(b[0], 80, first))), ["joint"])
                self.assertFalse(list(check.patches(b[1], 80, second)))

    def test_fitted_vote_accepts_simulated_strips_and_rejects_clean_maps(self):
        rng = np.random.default_rng(42)
        healthy = rng.standard_normal((6, 40, 40)).astype("f")
        edits = healthy.copy()
        edits[:, 10:35, 10:22] += 5
        targets = np.repeat(np.repeat(edits > 2, 2, axis=1), 2, axis=2)
        with (
            patch.object(study.base, "scores", return_value=healthy),
            patch.object(study, "variants", return_value=(edits, edits, targets)),
        ):
            check = study.Check.fit_reviewers([], None, [], [], 42)
            vote = check.votes["joint"]
            self.assertFalse(vote.accept(healthy).any())
            self.assertTrue(vote.accept(edits).all())
            self.assertEqual(check.decisions(edits), [{"joint": True}] * 6)

    def test_paired_report_counts_gains_and_losses_with_stable_size_ties(self):
        from io import StringIO

        from normal_parts import shared_overlay_detail_report as report

        targets = [np.ones(n, bool) for n in (3, 1, 1, 2, 1)]
        rows = {
            name: [(False, bool(v), float(v)) for v in values]
            for name, values in {
                "original": [1, 1, 0, 1, 0],
                "joint": [1, 0, 0, 1, 1],
            }.items()
        }
        stream = StringIO()
        with patch.object(report.sys, "stderr", stream):
            report.compare_hits(42, "fresh", targets, rows)
        self.assertEqual(stream.getvalue().strip(), "42 paired fresh 1 1 2 1 0")
