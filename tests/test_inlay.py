import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts.inlay import Inlay, choose, practice, project, register, strongest
from normal_parts.inlay_results import replay


class InlayTests(unittest.TestCase):
    def test_registration_recovers_shift(self):
        template = np.zeros((80, 100), "B")
        template[16:55, 30:68] = 255
        template[38:55, 30:43] = 0
        p = np.zeros((*template.shape, 3), "B")
        p[:, :, 2] = np.roll(template, (3, -5), (0, 1))
        m = register(p, template, 100, True)
        np.testing.assert_allclose(m[:, 2], [-5, 3], atol=0.25)
        recovered = cv.warpAffine(p[:, :, 2], m, (100, 80), flags=cv.WARP_INVERSE_MAP)
        np.testing.assert_array_equal(recovered, template)

    def test_training_preserves_reference(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.rand(16, 4, 32, 32)
            y, t = practice(x)
        torch.testing.assert_close(y[:, 2:], x[:, 2:])
        torch.testing.assert_close(
            y[:, :2].permute(0, 2, 3, 1)[t == 0], x[:, :2].permute(0, 2, 3, 1)[t == 0]
        )
        self.assertTrue((y != x).any())

    def test_projection_and_padding(self):
        x = np.zeros((12, 12), "f")
        x[3:5, 2:4] = 3
        x[8, 8] = 9
        score, mask = strongest(x)
        self.assertEqual(score, 12)
        prop = score, mask, np.float32([[0, 1, 2], [1, 0, 4]])
        result = project(prop, (20, 20), 1)
        self.assertEqual(result.sum(), 16)
        self.assertTrue(result[5:9, 4:8].all())
        self.assertFalse(strongest(-x)[1].any())

    def test_limits_and_prior(self):
        self.assertIsNone(choose([125, 10, 9], [100, 8, 1]))
        self.assertEqual(choose([130, 20, 9], [100, 8, 1]), "peak")
        prior = np.eye(10, dtype=bool)
        self.assertIs(Inlay().predict(None, prior), prior)

    @patch("normal_parts.inlay.Bridge.learn", return_value=None)
    def test_skip_without_paired_supports(self, learn):
        self.assertIsNone(Inlay.learn([], [], (42, 7)))

    def test_replay_checks_all_candidates(self):
        rows = {"a": {"x": [9, 0, 0], "y": [9, 1, 2]}}
        opts = {"peak": [[4, 5], [6, 7], [7, 10]]}
        r = {
            "limits": [5, 5, 5],
            "images": {k: [9, [0, 8, 0], opts] for k in rows["a"]},
        }
        out = replay(rows, {"a": r}, {"a"})
        self.assertEqual(out["a"], {"x": [9, 6, 7], "y": [9, 1, 2]})
        del opts["peak"]
        with self.assertRaises(ValueError):
            replay(rows, {"a": r}, {"a"})
