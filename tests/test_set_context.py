import unittest

import numpy as np
import torch

from normal_parts.set_context import ContextEncoder, SetContext, observe, select
from normal_parts.set_context_check import auc, match, preference


class ContextTests(unittest.TestCase):
    def test_leave_out_query_pixels(self):
        image = np.zeros((80, 80, 3), np.uint8)
        row = np.float32([[24, 32, 1], [39, 32, 1], [3, 4, 0]])
        p, _, a = observe(image, row, 18)
        image[27:37, 19:29] = 255
        q, _, b = observe(image, row, 18)
        self.assertTrue((p[0] != q[0]).any())
        np.testing.assert_array_equal(p[1], q[1])
        np.testing.assert_array_equal(a, b)

    def test_self_exclusion_and_order(self):
        torch.manual_seed(7)
        net = ContextEncoder(10, 4, "all")
        p = torch.randn(5, 4, 10)
        pos = torch.randn(5, 4, 2)
        scene = torch.randn(5, 4)
        a, b = net(p, pos, scene)
        c, d = net(p.flip(1), pos.flip(1), scene)
        torch.testing.assert_close(a, c.flip(1))
        torch.testing.assert_close(b, d.flip(1))
        p[:, 1] += 2
        x, y = net(p, pos, scene)
        torch.testing.assert_close(b[:, 1], y[:, 1])
        self.assertFalse(torch.allclose(b[:, 0], y[:, 0]))
        self.assertFalse(torch.allclose(a[:, 1], x[:, 1]))

    def test_relation_with_identical_marginals(self):
        # The two locations show the same randomly selected color.
        # Exchanging one component changes only the relationship.
        def data(n):
            x = torch.arange(n).float().remainder(2) * 200
            patches = x[:, None, None].repeat(1, 2, 12)
            positions = torch.tensor([[0.2, 0.3], [0.7, 0.3]]).repeat(n, 1, 1)
            return patches, positions, torch.zeros(n, 4)

        normal = data(16)
        wrong = normal[0].clone()
        wrong[:, 1] = wrong[:, 1].roll(1, 0)
        altered = (wrong, *normal[1:])
        models = {
            mode: SetContext.learn(data(64), 42, mode, steps=100)
            for mode in ("position", "peers")
        }
        self.assertEqual(select(models, normal), "peers")
        assignment = match(normal[1].numpy())
        self.assertGreater(preference(models["peers"], normal, assignment), 0.7)
        for key, expected in [("position", 0.5), ("peers", 1.0)]:
            scores = [
                models[key].scores(sample).numpy().ravel()
                for sample in (normal, altered)
            ]
            self.assertAlmostEqual(auc(*scores), expected)

    def test_assignment_uses_locations(self):
        pos = np.float32([[[0, 0], [1, 1]], [[0.9, 1], [0, 0.1]]])
        np.testing.assert_array_equal(match(pos)[0, 1], [1, 0])
        self.assertEqual(auc(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0.5)
