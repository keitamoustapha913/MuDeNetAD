import unittest

import numpy as np
import torch

from moving_presence import Inventory
from moving_repair import cutoff, fit, restore, review


class RepairTest(unittest.TestCase):
    def test_validation_requires_gap(self):
        points = np.array([[[0, 0], [5, 0], [10, 0]]] * 2)
        scores = np.array([[8.0, 6.0, 1.0], [9.0, 5.0, 4.0]])
        self.assertEqual(cutoff(scores, points, 2, 4), 4.5)
        scores[0, 2] = 5.0
        self.assertIsNone(cutoff(scores, points, 2, 4))
        self.assertIsNone(cutoff(scores, points, 2, 12))

    def test_truncate_map_at_image_boundary(self):
        mask = restore((10, 12), [0, 0], 3, np.ones((24, 24), "f"))
        self.assertEqual(mask.sum(), 16)
        self.assertTrue(mask[:4, :4].all())

    def test_review_only_unclaimed_candidates_in_short_sets(self):
        base = Inventory(
            lambda z: z[:, :, 0],
            lambda z: z[:, :, 1:],
            0,
            2,
            {"count": None, "match": False},
            4,
        )
        xy = np.tile([[4, 4], [5, 4], [15, 4], [20, 4]], (3, 1, 1))
        x = np.zeros((3, 4, 3))
        x[:, :, 0] = [[2, -1, -1, -1], [2, 1, 1, -1], [-1, -1, -1, -1]]
        network = lambda z: (
            np.tile([9, 8, 7, -1], (3, 1)),
            np.ones((3, 4, 24, 24), "f"),
        )
        reasons, masks = zip(
            *review(base, xy, x, None, np.ones((10, 26), bool), 2, network, 6)
        )
        self.assertEqual(reasons, ("partial", "normal", "missing"))
        self.assertTrue(masks[0][4, 15])
        self.assertFalse(masks[0][4, 5])
        self.assertTrue(masks[2].all())

    def test_decoder_is_matched_across_training_conditions(self):
        x = np.random.default_rng(42).integers(0, 256, (10, 4, 24, 24), dtype="B")
        state = torch.get_rng_state()
        score, a = fit(x, 42, True, steps=5)(x)
        control, b = fit(x, 42, False, steps=5)(x)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(score, control))

    def test_recount_confirms_both_neighbors_and_rejects_normal_noise(self):
        from moving_repair import reassess

        base = Inventory(
            lambda z: z[:, :, 0],
            lambda z: z[:, :, 1:],
            0,
            2,
            {"count": 1, "match": False},
            4,
        )
        xy = np.tile([[4, 4], [7, 4], [15, 4], [20, 4]], (3, 1, 1))
        x = np.zeros((3, 4, 3))
        x[:, :, 0] = [2, 1, -1, -1]
        x[:, :, 1] = [1, 0, 0, 0]
        x[2, 1, 1] = 1
        maps = np.zeros((3, 4, 24, 24), "f")
        maps[:, :2, :3, :] = 1
        maps[1, 1, :12, :] = 1

        def network(z):
            return np.tile([5.0, 4.0, 1.0, -1.0], (len(z), 1)), maps[: len(z)]

        reasons, masks = zip(
            *reassess(
                base, xy, x, x, np.ones((10, 26), bool), 2, network, x[:1], xy[:1]
            )
        )
        self.assertEqual(reasons, ("cleared", "partial", "exchange"))
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[1][3, 7])
        self.assertTrue(masks[2][4, 4])
