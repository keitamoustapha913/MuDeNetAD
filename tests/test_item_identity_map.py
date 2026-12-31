import unittest

import numpy as np
import torch

from item_identity_map import disagreement, expected, fit_patch, project


class ItemIdentityTests(unittest.TestCase):
    def test_inventory_inference_and_inconsistent_peers(self):
        logits = np.array([[-1, -1, 1], [-1, -1, -1], [1, 1, -1], [1, 1, 1]])
        # Two positive peers already exceed the count so keep own prediction.
        np.testing.assert_array_equal(
            expected(logits, 1), [[0, 0, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1]]
        )

    def test_local_sign_and_boundary_normalization(self):
        points = np.array([[48, 48], [48, 50], [48, 52]])
        fields = disagreement(np.full((2, 3), 2.0), np.array([False, True]), points)
        np.testing.assert_allclose(fields[:, 24, 24:27], [[2] * 3, [-2] * 3])
        self.assertTrue(np.isneginf(fields[:, 0, 0]).all())

    def test_projection_and_invalid_frame(self):
        frame = np.array([[0.75, 0, 4], [0, 0.75, 8]], "f")
        mark = np.zeros((48, 48), bool)
        mark[4, 5] = True
        a = project(mark, frame, (80, 80))
        self.assertTrue(a[12, 9])
        self.assertEqual(a.sum(), 1)
        self.assertFalse(project(mark, frame * np.nan, (80, 80)).any())

    def test_patch_learning_and_reproducibility(self):
        labels = np.array([0, 1, 0, 1], bool)
        x = np.repeat(labels[:, None, None].astype("f"), 10, axis=1)
        state = torch.random.get_rng_state()
        score = fit_patch(x, labels, 7, steps=25)(x)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        np.testing.assert_array_equal(score, fit_patch(x, labels, 7, steps=25)(x))
        self.assertGreater(score[labels].mean(), score[~labels].mean())
        with self.assertRaises(ValueError):
            fit_patch(x, labels * False, 7)
