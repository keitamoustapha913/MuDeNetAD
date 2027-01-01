import unittest

import numpy as np
import torch

from normal_parts import shared_subtypes as sub


class SubtypeTest(unittest.TestCase):
    def test_learn_unordered_split(self):
        rng = np.random.default_rng(42)
        examples = np.array([rng.permutation([0.0, 0.0, 1.0]) for _ in range(72)])
        x = np.repeat(examples[..., None], 6, axis=-1).astype("f")
        result = sub.split(x, 48, 42)
        self.assertIsNotNone(result)
        _, labels = result
        self.assertTrue(
            np.array_equal(labels, examples) or np.array_equal(labels, 1 - examples)
        )
        inconsistent = x.copy()
        inconsistent[-1] = 0
        self.assertIsNone(sub.split(inconsistent, 48, 42))
        self.assertIsNone(sub.split(x, 48, 42, shuffle=True))

    def test_distances_ignore_training_self_match(self):
        x = np.array([[[0.0], [3.0]], [[7.0], [15.0]]], dtype="f")
        bank = x[0]
        np.testing.assert_array_equal(sub.distances(x, bank, True), [3, 12])
        self.assertEqual(sub.distances(x[0], bank), 0)

    def test_native_sampling_on_rectangular_image(self):
        image = np.zeros((220, 640, 3), "B")
        image[85:125, 130:185] = 150
        rings, rays = sub.profiles(image, np.array([[52, 39], [25, 98]]), 5)
        np.testing.assert_array_equal(rings[0], 150)
        np.testing.assert_array_equal(rays[1], 0)
        self.assertEqual(rays.shape, (2, 64, 7))

    def test_votes_depend_on_consistency_with_inferred_label(self):
        labels = np.tile([0, 1], (8, 1))
        rays = (
            np.broadcast_to(labels[:, :, None, None], (8, 2, 12, 4)).copy().astype("f")
            * 255
        )
        state = torch.random.get_rng_state()
        net = sub.verifier(rays, labels, 7)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue((sub.agreement(net, rays, labels) > 0.95).all())
        rays[:, 0, :8] = 255
        self.assertTrue((sub.agreement(net, rays, labels) < 0.5).all())
        self.assertIsNone(sub.Subtypes.learn(None, [], [], 7))
