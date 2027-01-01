import unittest

import numpy as np
import torch

from context_pairs import learn, localize, scores


class PairTests(unittest.TestCase):
    def test_expansion_stays_in_cell(self):
        im = np.zeros((1, 12, 16, 3), np.uint8)
        im[0, 4:7, 7, 1] = 200
        masks = localize(
            im, (None, 80), [(0, (0, 0, 8, 12)), (0, (8, 0, 16, 12))], [True, False]
        )
        self.assertEqual(masks[0][0].sum(), 3)
        self.assertGreater(masks[1][0].sum(), 3)
        self.assertFalse(masks[1][0][:, 8:].any())

    def test_seed_and_inference_order(self):
        bank = torch.rand(16, 1, 24, 24)
        state = torch.get_rng_state()
        net = learn(bank, 7, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            scores(net, bank), scores(net, bank.flip(0))[::-1], atol=1e-5
        )

    def test_all_vacant_frame_does_not_require_a_pose(self):
        from context_cell_inspector import CellInspector

        model = CellInspector.__new__(CellInspector)
        model.shape = (60, 80)
        model.layout = ([np.array([10, 40, 70]), np.array([10, 30, 50])], 90.0)
        image = np.zeros((60, 80, 3), np.uint8)
        mask = model.predict(image, model.shape)
        self.assertEqual(mask.sum(), 60 * 40)
        with self.assertRaises(ValueError):
            model.predict(image[:30], model.shape)
