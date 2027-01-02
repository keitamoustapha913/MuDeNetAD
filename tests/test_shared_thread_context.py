import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts import shared_thread_context as tc
from normal_parts.shared_thread_context_report import reflected


class ThreadContextTests(unittest.TestCase):
    def setUp(self):
        self.crop = np.zeros((33, 184), "B")
        self.crop[16:32] = np.tile(np.array([0, 100, 200, 100], "B"), 46)
        self.check = Mock()
        self.check.model.ends = (100, 151)
        self.mask = np.zeros_like(self.crop)
        self.mask[:18, 60:75] = 1

    def test_verify_opposite_band_and_skip_truncated_window(self):
        self.assertTrue(tc.opposite(self.crop, 60))
        self.assertFalse(tc.opposite(self.crop[::-1], 60))
        self.assertFalse(tc.opposite(self.crop, 180))
        self.assertFalse(tc.opposite(np.zeros_like(self.crop), 60))

    def test_multiple_candidates_keep_their_own_scores(self):
        logits = self.mask[:24].astype("f")
        logits[:10, 100:115] = 1
        logits[:6, 10:38] = 1
        logits[:6, 157:168] = 1
        scores = np.zeros(133)
        scores[40] = 0.8
        scores[75] = 0.6
        items = list(tc.components(self.crop, logits, scores, 151))
        self.assertEqual([(a.score, a.depth) for a in items], [(0.8, 18), (0.6, 10)])
        np.testing.assert_array_equal(items[0].mask, self.mask)

    def test_lower_edge_predictions_are_restored(self):
        self.check.detector.return_value = torch.ones(2, 2, 184)
        fields = torch.zeros(2, 24, 184)
        fields[1, :18, 60:75] = 1
        self.check.segmenter.return_value = fields
        (item,) = tc.proposals(self.check, self.crop[::-1])
        self.assertTrue(item.supported)
        np.testing.assert_array_equal(item.mask, self.mask[::-1])

    def test_calibration_keeps_separate_healthy_limits(self):
        items = [
            tc.Candidate(self.mask, *v)
            for v in [(1, 11, True), (2, 9, True), (4, 16, False)]
        ]
        with patch.object(tc, "proposals", return_value=items):
            ctx = tc.Context.fit(self.check, [(SimpleNamespace(crop=self.crop), 100)])
        self.assertEqual(ctx.verified, (2, 11))
        self.assertEqual(ctx.all_parts, (4, 16))
        for score, depth, support, accept in [
            (2, 14, True, False),
            (3, 11, True, False),
            (5, 18, False, False),
            (3, 12, True, True),
        ]:
            with patch.object(
                tc,
                "proposals",
                return_value=[tc.Candidate(self.mask, score, depth, support)],
            ):
                self.assertEqual(ctx.select(self.crop)["joint"].any(), accept)

    def test_existing_warning_bypasses_alignment(self):
        ctx = tc.Context(self.check, (0, 0), (0, 0))
        prior = self.mask > 0
        with patch.object(tc.thread, "poses", return_value=iter(())):
            self.assertIs(ctx.options(None, prior)["joint"], prior)
        self.check.decide.assert_not_called()

    def test_live_prediction_skips_previous_detector(self):
        ctx = tc.Context(self.check, (0, 1), (0, 1))
        pose = SimpleNamespace(
            crop=self.crop, axis=np.array([1.0, 0.0]), origin=np.array([16.0, 16.0])
        )
        blank = np.zeros_like(self.crop, bool)
        candidate = tc.Candidate(self.mask, 1, 18, True)
        with patch.object(tc, "proposals", return_value=[candidate]):
            actual = ctx.decide([(pose, 151)], blank, compare=False)
        self.check.decide.assert_not_called()
        self.assertEqual(list(actual), ["joint"])
        np.testing.assert_array_equal(actual["joint"], self.mask > 0)

    def test_empty_calibration_preserves_previous_detector(self):
        ctx = tc.Context.fit(self.check, [])
        self.check.decide.return_value = {"joint": self.mask}
        self.assertIs(ctx.decide([], np.zeros_like(self.mask))["joint"], self.mask)
        self.assertIsNone(tc.Context.learn(None, [], [], 42))

    def test_rounded_edits_stay_in_aligned_part(self):
        pose = SimpleNamespace(crop=self.crop.copy())
        rng = np.random.default_rng(4)
        sides = set()
        for _ in range(12):
            crop, truth = reflected(pose, 100, rng)
            self.assertEqual(crop.shape, self.crop.shape)
            self.assertFalse(truth[:, :32].any() or truth[:, 116:].any())
            self.assertTrue(truth.any())
            sides.add(bool(truth[0].any()))
        self.assertEqual(sides, {True, False})
        np.testing.assert_array_equal(pose.crop, self.crop)
