import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import pose_trace as trace
from normal_parts import pose_trace_results as replay


class TraceTests(unittest.TestCase):
    def test_best_axis_order_and_gradients(self):
        net = trace.TraceNet()
        x = torch.randn(3, 8, 60, requires_grad=True)
        a = net(x)
        self.assertEqual(a.shape, (3,))
        torch.testing.assert_close(a, net(x.flip(1)))
        a.mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(x.grad.abs().sum() > 0)

    def test_highest_scoring_part_sets_score(self):
        nets = [trace.TraceNet(), trace.TraceNet()]
        x = torch.randn(3, 2, 7, 60)
        scores = trace.score(nets, x)
        np.testing.assert_allclose(scores, trace.score(nets, x.flip(1)))
        for i, net in enumerate(nets):
            np.testing.assert_allclose(scores[:, i], net(x).detach().numpy().max(1))

    def test_selection_and_tie(self):
        info = {"limits": [2, 1], "loss": [0.6, 0.1]}
        self.assertEqual(trace.votes([0, 1], info), [True, False, False])
        info["loss"] = [0.1, 0.6]
        self.assertEqual(trace.votes([0, 1], info), [True, False, True])

    def test_abstain_without_a_complete_pair(self):
        with self.assertRaises(ValueError):
            trace.train([[(0,), (0,)]], [None], 42)
        trained = (
            None,
            None,
            None,
            None,
            False,
            {s: (None, None, None) for s in trace.SEEDS},
        )
        self.assertEqual(trace.propose(None, {42: [], 7: []}, trained), ({}, {}))

    def test_only_sampled_signal_is_inverted(self):
        raw = np.full((2, 4, 60), 20, np.uint8)
        trained = (
            None,
            None,
            None,
            None,
            True,
            {42: (None, {"limits": [1, 1], "loss": [1, 2]}, None)},
        )
        with (
            patch.object(trace, "samples", return_value=raw),
            patch.object(trace, "score", return_value=np.array([[3.0, 2.0]])) as score,
        ):
            _, masks = trace.propose(None, {42: [0, 1]}, trained)
            self.assertEqual(masks, {})
            torch.testing.assert_close(
                score.call_args.args[1], trace.normalize([255 - raw])
            )

    def test_live_requires_agreement_and_preserves_input(self):
        info = {"limits": [2, 2], "loss": [2, 1]}
        trained = (
            lambda im: [],
            None,
            None,
            None,
            False,
            {s: (None, info, None) for s in trace.SEEDS},
        )
        im = np.zeros((4, 4, 3), np.uint8)
        blank = np.zeros((4, 4), bool)
        mask = ~blank
        with (
            patch.object(trace, "learn", return_value=trained),
            patch.object(trace, "propose") as propose,
        ):
            predict = trace.inspector(None, 42)
            self.assertIs(predict(im, mask), mask)
            propose.assert_not_called()
            propose.return_value = ({42: [1, 1], 7: [1, 2]}, {42: mask, 7: mask})
            self.assertIs(predict(im, blank), blank)
            propose.return_value = ({42: [1, 1], 7: [1, 1]}, {42: mask, 7: mask})
            self.assertIs(predict(im, blank), mask)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.items = {"x": (10, [[0, 0]])}
        scores = {"42": 100, "7": 100}
        self.original = {"normal": [scores], "test": {"x": [scores, {}]}}
        self.record = {
            "fit": {
                s: {
                    "pairs": 10,
                    "loss": [0.1, 0.2],
                    "accuracy": [0.7, 0.6],
                    "limits": [2.0, 2.0],
                }
                for s in scores
            },
            "test": {
                "x": [{s: [1, 3] for s in scores}, {s: [10, 4, 5] for s in scores}]
            },
        }

    def test_replace_decision_and_preserve_prior(self):
        rows = replay.compare(self.items, self.original, self.record, 42)
        self.assertEqual(rows["x"][1], [[0, 0], [0, 0], [4, 5], [0, 0], [4, 5]])
        self.items["x"] = (10, [[1, 2]])
        self.assertEqual(
            replay.compare(self.items, self.original, self.record, 42)["x"][1],
            [[1, 2]] * 5,
        )

    def test_reject_inconsistent_scores(self):
        for v in (float("nan"), 2):
            self.record["test"]["x"][0]["42"][0] = v
            with self.assertRaises(ValueError):
                replay.compare(self.items, self.original, self.record, 42)
