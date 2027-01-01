import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import shared_depth as depth


class DepthTests(unittest.TestCase):
    def test_learn_off_center_support(self):
        y, x = np.ogrid[:40, :40]
        depths = np.maximum(0, 20 - np.hypot(y - 15, x - 10)).astype("f")
        rng = torch.random.get_rng_state()
        learned = depth.support(depths[None], 42)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertGreater(learned[15, 10], learned[15, 30] + 0.4)
        weight = depth.weights(learned)
        self.assertEqual(weight.max(), 1)
        self.assertGreaterEqual(weight.min(), 0)

    def test_scores_do_not_mask_corners(self):
        class Constant(torch.nn.Module):
            def forward(self, x):
                return torch.zeros(len(x), 1, 40, 40)

        crops = [(0, 0, 80, np.zeros((80, 80, 3), "B"))]
        np.testing.assert_allclose(depth.scores(Constant(), crops)[0], 0.5)
        self.assertEqual(depth.scores(Constant(), []), [])

    def test_outline_threshold_only_grows_connected_region(self):
        z = np.zeros((40, 40), "f")
        z[3:7, 3:7] = 0.9
        z[7:10, 3:7] = 0.35
        z[20:30, 20:30] = 0.35
        self.assertIsNone(depth.outline(z, 1, 0.3, 40))
        self.assertEqual(depth.outline(z, 0.8, 0.4, 40).sum(), 16)
        self.assertEqual(depth.outline(z, 0.8, 0.3, 40).sum(), 28)

    def test_synthetic_coverage_uses_positives(self):
        target = np.zeros((80, 80), "f")
        target[:40] = 1
        z = np.zeros((40, 40), "f")
        z[:20] = 0.4
        crops = [(0, 0, 80, None)]
        with (
            patch.object(depth.scars, "edits", return_value=(None, target)),
            patch.object(depth, "scores", return_value=[z]),
        ):
            self.assertAlmostEqual(depth.coverage(None, crops, 7), 0.4)
        self.assertIsNone(depth.coverage(None, [], 7))

    def test_missing_model_and_existing_predictions(self):
        self.assertIsNone(depth.Depth.learn(None, [], [], 42))
        prior = np.eye(10, dtype=bool)
        self.assertIs(
            depth.Depth(None, {}, {}, 0.5).options(None, prior)["complete"], prior
        )
