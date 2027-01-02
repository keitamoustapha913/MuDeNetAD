import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_stroke_rank as stroke
from normal_parts.shared_stroke_weights import (
    Edits,
    Inspector,
    Weighted,
    optimize,
    signals,
)


class WeightTests(unittest.TestCase):
    def setUp(self):
        z = np.zeros((20, 20), "f")
        z[2:15, 5] = 3
        z[3:16, 11:13] = 1
        self.cs = list(stroke.marks(z))
        self.target = z > 2
        self.ranker = Mock()
        self.ranker.scores.side_effect = lambda vs: np.zeros(len(vs), "f")
        self.base = stroke.Review(None, self.ranker, None)

    def test_equal_weights_reproduce_old_product(self):
        x = signals(self.ranker, self.cs)
        np.testing.assert_allclose(
            x.sum(1).exp().numpy(),
            stroke.evidence(self.ranker, self.cs)[:, -1],
            rtol=1e-5,
        )

    def test_missed_edits_count_and_empty_targets_are_excluded(self):
        edits = Edits.collect(
            self.ranker,
            [
                (self.cs, self.target),
                ([], self.target),
                ([], ~np.ones_like(self.target)),
            ],
        )
        self.assertEqual(len(edits.actual), 2)
        score = edits.dice(torch.ones(3), torch.full((1, 3), -50.0))
        self.assertAlmostEqual(float(score), 25.0)

    def test_no_supervision_keeps_equal_weights(self):
        for pairs in ([], [([], self.target)]):
            edits = Edits.collect(self.ranker, pairs)
            torch.testing.assert_close(
                optimize(edits, torch.zeros((1, 3))), torch.ones(3)
            )

    def test_validation_controls_threshold_only(self):
        examples = [(self.cs, self.target)]
        train = [[self.cs[1]]]
        a = Weighted.calibrate(self.base, examples, train, [[]])
        b = Weighted.calibrate(self.base, examples, train, [self.cs])
        torch.testing.assert_close(a.weights, b.weights)
        self.assertGreater(b.limit, a.limit)
        self.assertFalse(b.mask(self.cs, self.target.shape).any())
        self.assertFalse(b.mask([], self.target.shape).any())
        self.assertTrue(a.mask(self.cs, self.target.shape).any())
        self.assertAlmostEqual(float(a.weights.sum()), 3.0, places=5)

    def test_inspector_preserves_previous_warning(self):
        stage = stroke.StrokeInspector(None, Mock())
        stage.base = Mock()
        base = Mock(base=stage)
        base.predict.return_value = self.target
        review = Weighted(self.base, torch.ones(3), 0.0)
        with (
            patch.object(stroke.Previous, "learn", return_value=base),
            patch.object(Weighted, "learn", return_value=review),
        ):
            model = Inspector.learn([], [], [], 42)
        self.assertIs(model.predict(None), self.target)

    def test_local_retraining_includes_separate_controls(self):
        from normal_parts.shared_stroke_weights_report import adapted, predict

        examples = [(self.cs, self.target)]
        review = Weighted(self.base, torch.ones(3), 0.0)
        methods = adapted({"regularized": review}, [self.cs] * 4, examples, 42)
        masks = predict(methods, self.cs, self.target.shape)
        for name in (
            "local_fixed",
            "local_learned",
            "refit_weights",
            "refit_ranker",
            "refit_both",
        ):
            self.assertFalse(masks[name].any())
