import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import live_composition_check as replay
from normal_parts import material_origin as mo


class MaterialOrigin(unittest.TestCase):
    def setUp(self):
        self.train = np.zeros((5, 32, 64, 3), "B")
        self.train[:, :, 32:, 2] = 220
        left = np.indices((32, 64))[1] < 32
        self.areas = [left, ~left]
        self.base = np.stack([a[::4, ::4] for a in self.areas], -1).astype("f")
        self.base[0, 0] = [0, 1]

    def test_patch_learning_uses_appearance(self):
        state = torch.get_rng_state()
        predict = mo.learn(self.train, self.areas, 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        probs = predict(self.train[0, :, ::-1].copy())
        self.assertGreater(probs[3, 1, 1], 0.9)
        self.assertGreater(probs[3, -2, 0], 0.9)

    def test_requires_regions_and_calibration(self):
        self.assertIsNone(mo.fit_images(self.train, self.train[:0]))
        with patch.object(mo.change_regions, "stable", return_value=self.areas[:1]):
            self.assertIsNone(mo.fit_images(self.train, self.train))

    def test_connected_margin(self):
        propose = mo.calibrate(lambda x: x, self.areas, [self.base])
        example = self.base.copy()
        example[2, 2:5] = [0, 1]
        one, three = propose(example)
        self.assertTrue(one.any())
        self.assertFalse(three.any())
        example[3, 4] = [0, 1]
        _, three = propose(example)
        self.assertTrue(three.any())
        self.assertFalse(three[:, 32:].any())

    def test_only_expand_existing_small_mask(self):
        with (
            patch.object(mo.change_regions, "stable", return_value=self.areas),
            patch.object(mo, "learn", return_value=lambda x: x),
        ):
            refine = mo.fit_images(self.train, [self.base] * 5)
        anomaly = self.base.copy()
        anomaly[3:6, 2:5] = [0, 1]
        prior = np.zeros_like(self.areas[0])
        self.assertIs(refine(anomaly, prior), prior)
        prior[16, 12] = True
        self.assertGreater(refine(anomaly, prior).sum(), 1)
        prior[:] = True
        self.assertIs(refine(anomaly, prior), prior)

    def test_replay_preserves_empty_and_large_masks(self):
        previous = {"p": {k: (20, [[1 if k else 0, k]]) for k in (0, 1, 10)}}
        proposals = {k: [20, 9, 15] for k in previous["p"]}
        with patch.object(
            replay, "read", return_value={"7": {"p": {"triple": proposals}}}
        ):
            result = replay.overlay_rows(previous, origin="triple", seed=7)
        self.assertEqual([v[1][-1][1] for v in result["p"].values()], [0, 15, 10])
