import unittest

import numpy as np
import torch

from context_cells import fields, learn, pose, reference, restore


class CellsTests(unittest.TestCase):
    def test_isolation_ignores_remote_fragment_in_pose(self):
        image = np.zeros((56, 60, 3), np.uint8)
        image[20:30, 12:38, 1] = 200
        other = image.copy()
        other[39:47, 0, 1] = 200
        base = pose(image, 90)[1]
        np.testing.assert_allclose(pose(other, 90, isolate=True)[1], base)
        self.assertFalse(np.allclose(pose(other, 90)[1], base))
        self.assertIsNone(pose(image * 0, 90))

    def test_inverse_mapping_clips_to_cell(self):
        matrix = np.array([[1.0, 0.0, 4.0], [0.0, 1.0, 3.0]])
        mask = np.zeros((57, 57), bool)
        mask[4, 6] = True
        result = restore((32, 32), (8, 9, 14, 15), matrix, mask)
        self.assertEqual(result.sum(), 1)
        self.assertTrue(result[10, 10])

    def test_batch_and_single_frame_agree(self):
        tiles = np.random.default_rng(42).integers(
            0, 256, (4, 57, 57, 3), dtype=np.uint8
        )
        ref = reference(tiles)
        state = torch.get_rng_state()
        net = learn(tiles, ref, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            list(fields(tiles, ref, net))[2],
            next(fields(tiles[2:3], ref, net)),
            atol=1e-5,
        )
