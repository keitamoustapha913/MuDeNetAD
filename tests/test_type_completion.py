import unittest

import numpy as np
import torch

from normal_parts.type_completion import TypeCompletion, patches


class TypeTests(unittest.TestCase):
    def test_patch_extraction_is_local(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[50:, 50:] = 255
        data = patches(image, np.array([[25, 25], [75, 75]]), 10)
        self.assertEqual(data.shape, (2, 32, 32))
        self.assertTrue((data[0] == 0).all())
        self.assertTrue((data[1] == 255).all())

    def test_hidden_pixels_cannot_affect_context_and_order_is_irrelevant(self):
        net = TypeCompletion(3)
        x = torch.rand(3, 5, 32, 32) * 255
        own, context = net(x)
        perm = [3, 1, 0, 4, 2]
        a, b = net(x[:, perm])
        torch.testing.assert_close(a, own[:, perm])
        torch.testing.assert_close(b, context[:, perm])
        x[:, 2] = 0
        torch.testing.assert_close(net(x)[1][:, 2], context[:, 2])

    def test_predicts_hidden_type_from_exchangeable_examples(self):
        rng = np.random.default_rng(42)
        labels = np.stack([rng.permutation([0, 0, 1, 1]) for _ in range(60)])
        data = np.uint8(
            40 + labels[:, :, None, None] * 130 + rng.normal(size=(60, 4, 32, 32))
        )
        state = torch.random.get_rng_state()
        net = TypeCompletion.fit(data[:50], labels[:50], 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        own, other = net.measure(data[50:])
        np.testing.assert_array_equal(own.argmax(-1), labels[50:])
        np.testing.assert_array_equal(other.argmax(-1), labels[50:])
