import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.material_marks import (
    Marks,
    ReflectedScores,
    best_pair,
    calibrate,
    distinct_masks,
    excess,
    hard_examples,
    outline,
    restore,
    scan,
)


class MarkTests(unittest.TestCase):
    def test_no_candidates_on_blank_field(self):
        area = np.ones((80, 80), bool)
        im = np.zeros((80, 80, 3), "B")
        self.assertEqual(scan(im, area, 2, 0), [])
        self.assertIsNone(Marks.fit([im], [im], 7))
        self.assertEqual(best_pair([], None), (0.0, ()))

    def test_alignment_is_relative_to_both_marks(self):
        hits = [
            ((10, 20, 0), None),
            ((35, 20, 0), None),
            ((65, 20, np.pi / 2), None),
            ((13, 20, 0), None),
        ]
        with patch(
            "normal_parts.material_marks.ratings",
            return_value=np.array([3.0, 4.0, 9.0, 2.0]),
        ):
            score, pair = best_pair(hits, None)
            self.assertGreater(score, 0.9)
            self.assertEqual(pair, tuple(hits[:2]))

    def test_outline_follows_learned_color_axis(self):
        p = np.zeros((33, 21, 3), "B")
        p[:, :, 1] = 180
        p[11:22, 8:13, 1] = 40
        p[:3, :, 1] = 40
        for angle in [0, np.pi / 2]:
            mask = outline(p, (40, 35, angle), (80, 80), 1, 0)
            self.assertTrue(mask[35, 40])
            self.assertTrue(mask[39, 40] if angle else mask[35, 44])
            self.assertFalse(mask[49, 40] if angle else mask[35, 54])
        self.assertFalse(restore(np.zeros((33, 21)), (40, 35, 0), (80, 80)).any())

    def test_preserve_existing_warning_and_require_strict_improvement(self):
        area = np.ones((80, 80), bool)
        m = Marks(area, 2, 0, None, 0.5)
        im = np.zeros((80, 80, 3), "B")
        with patch(
            "normal_parts.material_marks.best_pair", return_value=(0.5, ())
        ) as pair:
            self.assertIs(m.fill(im, area), area)
            pair.assert_not_called()
            self.assertIsNone(m.propose(im))

    def test_overlapping_views_cannot_inflate_the_learned_count(self):
        area = np.ones((80, 80), bool)
        patch_image = np.zeros((33, 21, 3), "B")
        patch_image[:, :, 2] = 180
        patch_image[11:22, 8:13, 2] = 40
        hits = [
            ((25, 35, 0), patch_image),
            ((27, 35, 0), patch_image),
            ((40, 35, np.pi / 2), patch_image),
        ]
        with patch(
            "normal_parts.material_marks.ratings",
            return_value=np.array([2.0, 3.0, 1.0]),
        ):
            marks = distinct_masks(hits, None, area, 2, 0)
            self.assertEqual([z for z, _ in marks], [3.0, 1.0])
            self.assertEqual(calibrate([[], hits], None, area, 2, 0), (3.0, 1.0))
            mask = excess(marks, (4.0,))
            self.assertTrue(mask[35, 27] and mask[35, 40])
            self.assertIsNone(excess(marks, (3.0, 1.0)))

    def test_single_high_score_and_excess_count(self):
        a, b, c = np.eye(3, dtype=bool)
        marks = [(5.0, a), (2.0, b), (1.0, c)]
        np.testing.assert_equal(excess(marks, (4.0, 3.0, 1.0)), a)
        np.testing.assert_equal(excess(marks, (6.0, 3.0)), a | b | c)
        np.testing.assert_equal(excess(marks, (6.0, 1.5, 1.0)), a | b)
        self.assertIsNone(excess([], ()))

    def test_no_positive_classifier_scores(self):
        area = np.ones((80, 80), bool)
        with patch(
            "normal_parts.material_marks.ratings", return_value=np.array([0.0, -1.0])
        ):
            self.assertEqual(calibrate([[(None, None)] * 2], None, area, 2, 0), ())

    def test_hard_examples_rank_globally_without_changing_normalization(self):
        net = torch.nn.Sequential(torch.nn.BatchNorm1d(1))
        data = torch.arange(150, dtype=torch.float32).reshape(-1, 1)
        for training in [True, False]:
            net.train(training)
            self.assertEqual(hard_examples(net, data).tolist(), [149, 148, 147])
            self.assertEqual(net.training, training)
            self.assertEqual(net[0].num_batches_tracked.item(), 0)
            self.assertEqual(hard_examples(net, data[:1]).tolist(), [0])

    def test_mined_fallback_preserves_ranked_masks(self):
        area = np.ones((80, 80), bool)
        im = np.zeros((80, 80, 3), "B")
        first, second = np.eye(2, dtype=bool)
        model = Marks(area, 2, 0, None, None, (4.0,), fallback=(None, (1.0,)))
        with patch(
            "normal_parts.material_marks.distinct_masks", return_value=[(5.0, first)]
        ) as detect:
            np.testing.assert_equal(model.propose(im), first)
            detect.assert_called_once()
        with patch(
            "normal_parts.material_marks.distinct_masks",
            side_effect=[[(4.0, first)], [(2.0, second)]],
        ):
            np.testing.assert_equal(model.propose(im), second)
        with patch(
            "normal_parts.material_marks.distinct_masks",
            side_effect=[[], [(1.0, second)]],
        ):
            self.assertIsNone(model.propose(im))

    def test_reflections_make_scores_invariant_to_local_axes(self):
        class Corner(torch.nn.Module):
            def forward(self, x):
                return x[:, :, 0, 0]

        net = ReflectedScores(Corner())
        x = torch.arange(48, dtype=torch.float32).reshape(2, 1, 4, 6)
        for dims in [(2,), (3,), (2, 3)]:
            torch.testing.assert_close(net(x.flip(dims)), net(x))
        torch.testing.assert_close(net(x), torch.tensor([[11.5], [35.5]]))

    def test_wide_search_preserves_first_classifier_inputs(self):
        image = np.zeros((80, 80, 3), "B")
        area = np.ones((80, 80), bool)
        model = Marks(
            area, 2, 0, None, None, (4.0,), fallback=(None, (2.0,)), candidates=24
        )
        hits = list(range(24))
        with (
            patch("normal_parts.material_marks.scan", return_value=hits),
            patch(
                "normal_parts.material_marks.distinct_masks", return_value=[]
            ) as detect,
        ):
            self.assertIsNone(model.propose(image))
            self.assertEqual(
                [c.args[0] for c in detect.call_args_list], [hits[:12], hits]
            )

    def test_validation_patches_only_used_for_calibration(self):
        train = list(range(5))
        valid = list(range(5, 10))
        found = (np.ones((80, 80), bool), 2, 0)

        def candidates_for(im, *args, candidates):
            return [(None, im)] * candidates

        with (
            patch("normal_parts.material_marks.discover", return_value=found),
            patch("normal_parts.material_marks.scan", side_effect=candidates_for),
            patch(
                "normal_parts.material_marks.train_verify",
                return_value=torch.nn.Identity(),
            ) as train_net,
            patch(
                "normal_parts.material_marks.calibrate", return_value=()
            ) as calibrate_net,
        ):
            model = Marks.fit(train, valid, 42)
            self.assertIsInstance(model.fallback[0], ReflectedScores)
            for call, size in zip(train_net.call_args_list, [12, 24], strict=True):
                self.assertEqual(call.args[1], [i for i in train for _ in range(size)])
            for call in calibrate_net.call_args_list:
                self.assertEqual([g[0][1] for g in call.args[0]], train + valid)

    def test_curved_edits_reproducible_and_misses_count_as_zero(self):
        from normal_parts.material_marks_check import arc_check, arc_edits

        area = np.zeros((100, 100), bool)
        area[10:90, 10:90] = True
        image = np.full((100, 100, 3), 200, "B")
        inputs = [image, image]
        edits = list(arc_edits(area, inputs))
        self.assertEqual(len(edits), 2)
        for (im, truth), (duplicate, mask) in zip(
            edits, arc_edits(area, inputs), strict=True
        ):
            np.testing.assert_equal(im, duplicate)
            np.testing.assert_equal(truth, mask)
            self.assertTrue(truth.any())
            self.assertFalse(truth[~area].any())
        with patch.object(
            Marks, "propose", side_effect=[edits[0][1].astype(bool), None]
        ):
            self.assertEqual(
                arc_check(Marks(area, 2, 0, None, 1.0), edits), [2, 1, 50.0]
            )
