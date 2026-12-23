import unittest

import numpy as np
import torch

from normal_parts.context import ContextNet
from normal_parts.discovery import appearance_modes, discover, regions
from normal_parts.residual import synthesize


class NormalPartsTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_masked_network_does_not_copy_the_held_out_component(self):
        model = ContextNet(3, 4)
        x = torch.randn(6, 3, 4)
        other = x.clone()
        other[:, 1] += 50
        torch.testing.assert_close(model(x)[:, 1], model(other)[:, 1])

    def test_relationship_reacts_to_swaps_but_ignores_independent_component(self):
        rng = np.random.default_rng(42)
        anchors = np.eye(3)[np.arange(180) % 3]
        codes = np.stack([anchors, anchors[:, ::-1], rng.random((180, 3))], axis=1)
        net = ContextNet.fit(codes, seed=42)
        self.assertLess(net.deviations(codes).max(), 1)
        codes[:, 1] = np.roll(codes[:, 1], 1, axis=0)
        gaps = net.deviations(codes)
        self.assertTrue((gaps[:, 1] > 1).all())
        self.assertFalse((gaps[:, 2] > 1).any())

    def test_motion_discovery_moves_with_synthetic_parts(self):
        rng = np.random.default_rng(1)
        flow = np.zeros((48, 36, 48, 2), "f")
        for x, y in [(3, 6), (26, 19)]:
            flow[:, y : y + 10, x : x + 12] = rng.normal(0, 6, (48, 1, 1, 2))
        mask, _ = discover(flow)
        boxes = regions(mask, flow)
        self.assertEqual(len(boxes), 2)
        for actual, expected in zip(boxes, [(12, 24, 48, 40), (104, 76, 48, 40)]):
            np.testing.assert_allclose(actual, expected, atol=4)

    def test_mode_count_is_not_fixed(self):
        images = np.array(
            [np.full((32, 32, 3), v, np.uint8) for v in (30, 190) for _ in range(10)]
        )
        self.assertEqual(len(np.unique(appearance_modes(images))), 2)

    def test_synthetic_labels_do_not_mutate_training_data(self):
        sample = np.full((100, 100, 3), 120, np.uint8)
        altered, mask = synthesize(sample, np.random.default_rng(1))
        self.assertTrue((sample == 120).all())
        self.assertGreater(mask.sum(), 0)
        self.assertTrue((sample != altered).any())
