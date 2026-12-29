import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_end_surface as ends


class EndSurfaceTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:49, :32]
        self.grids = np.stack(
            [np.dstack([2 * x + shift, y + 10]) for shift in (10, 80)]
        )
        self.shape = (80, 160)

    def test_width_transition_moves_with_healthy_pattern(self):
        pattern = np.ones((49, 106), "B")
        self.assertIsNone(ends.endpoint([pattern]))
        for width in (9, 17):
            sample = pattern.copy()
            sample[:20, width:] = 0
            self.assertEqual(ends.endpoint([sample, sample]), width)

    def compare(self, scores):
        with patch.object(ends, "scores", return_value=np.asarray(scores)):
            return ends.compare((13,), np.ones(2), None, self.grids, self.shape, 4)

    def test_both_checks_must_select_same_component(self):
        out = self.compare([[2, 1], [0, 2]])
        self.assertEqual(set(out), {"neighbors", "coating"})
        self.assertFalse((out["neighbors"] & out["coating"]).any())

    def test_margin_follows_selected_component(self):
        out = self.compare([[1, 2], [2, 2]])
        self.assertFalse(out["margin"][30, 20])
        self.assertTrue(out["agreement"][30, 85])
        self.assertGreater(out["margin"].sum(), out["agreement"].sum())
        self.assertTrue(out["margin"][out["agreement"]].all())

    def test_fit_repeats_and_preserves_rng(self):
        views = np.random.default_rng(42).integers(256, size=(6, 49, 32, 3), dtype="B")
        before = torch.get_rng_state()
        results = [ends.scores(ends.fit(views, 13, 7), views) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        np.testing.assert_array_equal(*results)
        self.assertEqual(results[0].shape, (6, 2))
        self.assertTrue(np.isfinite(results[0]).all())

    def test_no_inventory_keeps_every_record(self):
        prior = [(True, False, 4, 0, 0)]
        result = ends.extend(None, {7: {"template": prior}}, {}, None)
        self.assertEqual(result[7], dict.fromkeys(ends.METHODS, prior))
