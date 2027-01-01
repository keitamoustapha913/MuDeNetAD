import unittest

import numpy as np
import torch

from normal_parts.shared_insert import Segment, inputs, insert


class InsertTest(unittest.TestCase):
    def test_synthetic_target(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.rand(16, 3, 64, 64)
            edited, target = insert(x, torch.rand(8, 3))
        self.assertTrue(torch.equal(edited[:4], x[:4]))
        self.assertTrue(torch.equal((edited - x) * (target == 0), torch.zeros_like(x)))
        self.assertTrue(target[4:].amax() > 0)
        self.assertTrue(torch.all((target >= 0) & (target <= 1)))

    def test_image_shape(self):
        batch = np.zeros((3, 64, 64, 3), "B")
        x = inputs(batch, np.zeros((64, 64, 3), "f"))
        with torch.no_grad():
            self.assertEqual(Segment()(x).shape, (3, 1, 64, 64))

    def test_connected_growth_excludes_other_parts(self):
        from normal_parts.shared_insert import complete

        im = np.zeros((80, 80, 3), "B")
        im[5:30, 5:30] = 120
        im[40:70, 40:70] = 180
        field = np.zeros((80, 80), "f")
        field[5:25, 5:25] = 1
        other, mask = complete(im, field)["join18"]
        self.assertEqual(other, 900 + 625 - 400)
        self.assertEqual(mask.sum(), 625)
        self.assertFalse(mask[40:, 40:].any())

    def test_neural_selection_protects_inventory_and_stains(self):
        from normal_parts.shared_explain import choose

        opts = {"1_25": (2, 700), "clip32": (0.4, 650)}
        self.assertIsNone(choose(350, opts))
        opts["clip32"] = (1.0, 650)
        self.assertIsNone(choose(2000, opts))
        self.assertEqual(choose(350, opts), "1_25")
        opts["join18"] = (1.0, 850)
        self.assertEqual(choose(350, opts), "join18")
        opts["join18"] = (1.0, 1550)
        self.assertEqual(choose(350, opts), "1_25")

    def test_compact_residual(self):
        from normal_parts.shared_explain import choose

        self.assertEqual(
            choose(1100, {"piece": (0.9, 600), "hull": (0.9, 650)}), "hull"
        )
        self.assertIsNone(choose(1100, {"piece": (0.9, 300), "hull": (0.9, 650)}))
        self.assertIsNone(choose(0, {"piece": (0.9, 600), "hull": (0.9, 650)}))

    def test_absent_shape(self):
        from normal_parts.shared_explain import template

        self.assertIsNone(template(np.zeros((2, 64, 64, 3), "B")))
