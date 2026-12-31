import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import surface_depth as depth
from normal_parts.live_composition_check import overlay_rows


class LearnedSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((90, 90), bool)
        self.train = np.zeros((6, 90, 90, 3), "B")
        self.image = self.train[0].copy()
        self.image[36:54, 36:54] = 220
        self.left = lambda im: np.indices((30, 30))[1] < 9
        self.all = lambda im: np.ones((30, 30), bool)

    def test_same_fitted_inputs_for_training_and_live_check(self):
        def model(z):
            return 1 + z[:, 0]

        with patch.object(
            depth.flow.density,
            "fit",
            return_value=(model, torch.zeros(18), torch.ones(18)),
        ) as fit:
            live = depth.fit_shared(
                self.train, self.train, self.mask, [self.left, self.all]
            )
            self.assertEqual(fit.call_args.args[0].shape, (540, 18))
            audit = depth.fit_shared(
                self.train, self.train, self.mask, [self.left, self.all], audit=True
            )
        narrow, paired, clean = audit(self.image)
        self.assertFalse(narrow.any() or paired.any())
        self.assertTrue(clean[45, 45])
        prior = np.zeros_like(self.mask)
        np.testing.assert_array_equal(live(self.image, prior), clean)
        self.assertIs(live(self.image, self.mask), self.mask)

    def test_empty_gate_declines_fit(self):
        def empty(im):
            return np.zeros((30, 30), bool)

        self.assertIsNone(
            depth.fit_shared(self.train, self.train, self.mask, [empty, self.all])
        )

    def test_two_gates_fit_once(self):
        sc = depth.interior_scales
        with (
            patch.object(depth.flow, "fit_density", return_value=(self.mask, [])),
            patch.object(sc, "margin", return_value=9),
            patch.object(
                depth.interior_depth, "fit", side_effect=[self.left, self.all]
            ) as fit,
            patch.object(sc, "detector", return_value=None),
        ):
            detector, shared = sc.fit_shared(self.train, self.train, learned=True)
            self.assertIsNone(detector)
            self.assertIs(shared[0], self.mask)
            self.assertEqual(shared[1], [self.left, self.all])
            self.assertEqual(fit.call_count, 2)

    def test_replay_preserves_first_positive(self):
        row = {"p": {"x": (20, [[0, 0]])}}
        record = {"p": {"paired": {"x": [20, 12, 15]}, "clean": {"x": [20, 14, 18]}}}
        with patch("normal_parts.live_composition_check.read", return_value=record):
            for mode in ("paired", "clean"):
                row = overlay_rows(row, learned_cores=mode)
        self.assertEqual(row["p"]["x"][1][-1], [12, 15])
