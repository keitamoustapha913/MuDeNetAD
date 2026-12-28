import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_silhouette import (
    Silhouette,
    depth,
    fit,
    infer,
    paint,
    residual,
    sections,
)
from normal_parts.site_silhouette_results import review


class SilhouetteTests(unittest.TestCase):
    def test_directions_and_empty_lines(self):
        im = np.zeros((8, 10, 3), "B")
        im[2:7, 3:8] = 200
        top, bottom, left, right = depth(im, 100)
        self.assertEqual((top[4], bottom[4], left[3], right[3]), (2, 1, 3, 2))
        self.assertEqual((top[1], right[0]), (8, 10))

    def test_reference_rejects_jitter(self):
        rows = np.full((20, 320), 12)
        rows[:, 100] = np.arange(20)
        rows[:, 190:] = 0
        self.assertEqual(sections(rows, 100), [(0, 100), (101, 190)])

    def test_common_motion_cancels(self):
        self.assertFalse(residual(np.arange(50) + 6, np.arange(50)).any())

    def test_reconstruct_from_each_edge(self):
        line = np.array([4, 4, 4])
        d = np.array([0, 2, 0])
        for i, coords in enumerate(
            [[(2, 2), (3, 2)], [(6, 2), (7, 2)], [(2, 2), (2, 3)], [(2, 8), (2, 9)]]
        ):
            m = paint((10, 12), i, 1, line, d)
            self.assertEqual(list(map(tuple, np.argwhere(m))), coords)

    def test_healthy_model_and_seed(self):
        t = np.zeros((3, 88))
        before = torch.get_rng_state()
        net = fit([[t]], 42, steps=2)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(infer(net, t).shape, t.shape)

    def test_foreground_occlusion(self):
        im = np.full((120, 100, 3), 200, "B")
        im[:10] = 15
        im[10:20, 40:55] = 70
        model = Silhouette(
            100, [(0, 0, 100, np.full(100, 10))], torch.nn.Identity(), 1.0, 1.0
        )
        masks = model.options(im)
        self.assertTrue(masks["combined"].any())
        self.assertFalse(masks["learned"].any())
        im[10:20, 40:55] = 15
        self.assertTrue(model.options(im)["learned"].any())

    def test_archive_agrees_with_live_area_rule(self):
        model = Silhouette(0, [], None, 0, 0)
        new = np.arange(6) < 3
        for size in (0, 1, 3, 5):
            old = np.arange(6) < size
            with patch.object(model, "options", return_value={"learned": new}):
                m = model.refine(None, old)
            out = review({"a": [1, 0, size]}, {"learned": {"a": [1, 1, 3]}}, "learned")
            self.assertEqual(out["a"][2], m.sum())

    def test_pool_calibration_and_skip_missing_profiles(self):
        from normal_parts.site_silhouette import shared

        def profile(height):
            rows = np.full((2, 80), height, dtype="f")
            return ((100, [rows], [[(0, 80)]]), [rows], [rows + 1])

        groups = {"weak": profile(1), "strong": profile(6), "empty": (None, [], [])}
        with patch(
            "normal_parts.site_silhouette.fit", return_value=torch.nn.Identity()
        ):
            models = shared(groups, 7)
        self.assertIsNone(models["empty"])
        self.assertEqual(models["weak"].limit, 7)
        self.assertEqual(models["strong"].raw_limit, 7)
        self.assertIs(models["weak"].net, models["strong"].net)

    def test_no_fixed_edges_skip_training(self):
        from normal_parts.site_silhouette import shared

        self.assertEqual(shared({"empty": (None, [], [])}, 42), {"empty": None})
