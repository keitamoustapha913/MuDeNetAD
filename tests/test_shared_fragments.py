import unittest
from types import SimpleNamespace

import numpy as np
import torch

from normal_parts.shared_fragments import (
    Fragments,
    Inspector,
    components,
    find_layout,
    hypotheses,
    train,
)
from normal_parts.shared_territories import Territories


class FragmentTests(unittest.TestCase):
    def test_components_ignore_gray(self):
        im = np.full((20, 30, 3), 120, "B")
        im[3:7, 5:14] = [10, 120, 240]
        im[10:12, 7:9] = 255
        z, lab, stats, centers = components(im, 60)
        self.assertEqual(z[5, 5], 230)
        self.assertEqual(lab[10, 7], 0)
        self.assertEqual(stats[:, 4].tolist(), [36])
        np.testing.assert_allclose(centers, [[9, 4.5]])

    def test_no_layout_passes_prior_through(self):
        self.assertIsNone(Fragments.learn(None, [], [], 42))
        im = np.zeros((30, 30, 3), "B")
        mask = im[:, :, 0] > 0
        base = SimpleNamespace(predict=lambda image: mask)
        self.assertIs(Inspector(base, None).predict(im), mask)
        self.assertIsNone(find_layout(base))

    def test_find_learned_layout_through_wrappers(self):
        layout = Territories(np.zeros((1, 1)), np.ones((1, 1)), np.ones(512), 4, 1, 0.2)
        nested = SimpleNamespace(base=SimpleNamespace(layout=layout))
        self.assertIs(find_layout(nested), layout)
        blank = np.zeros((2, 32, 32, 3), "B")
        self.assertIsNone(Fragments.learn(layout, blank, blank, 42))

    @staticmethod
    def example():
        body = np.zeros((19, 19), "f")
        body[7:12, 4:14] = 180
        extension = np.zeros_like(body)
        extension[9, 14:18] = 1
        return body, extension

    def test_both_sides_in_rotation_search(self):
        shapes, extensions, mats, sides, cuts = hypotheses(*self.example())
        self.assertEqual(set(sides), {-1, 1})
        self.assertEqual(mats.shape, (len(cuts), 2, 3))
        np.testing.assert_allclose(np.linalg.norm(shapes, axis=(1, 2)), 1, atol=1e-5)
        self.assertTrue(np.all(extensions >= 0))

    def test_network_learns_hidden_side_and_preserves_rng(self):
        body, extension = self.example()
        bank = np.stack([np.dstack([body, body + extension * 100])] * 10)
        state = torch.random.get_rng_state()
        net, inp, out = train(bank, body, extension, 60, 55, 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        with torch.no_grad():
            for left in (True, False):
                hidden = np.broadcast_to((np.arange(19) < 9) == left, body.shape)
                x = torch.tensor((body * ~hidden)[inp] / 255)
                pred = net(x).sigmoid().numpy() > 0.5
                truth = (((body > 0) | (extension > 0)) & hidden)[out]
                self.assertLess(np.count_nonzero(pred != truth), 4)
