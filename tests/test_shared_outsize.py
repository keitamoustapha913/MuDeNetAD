import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import shared_outsize as out


def rings():
    image = np.zeros((160, 320, 3), "B")
    for x in (80, 240):
        cv.circle(image, (x, 80), 50, (220, 220, 220), -1)
        cv.circle(image, (x, 80), 23, (0, 0, 0), -1)
    return image


class OutsizeTests(unittest.TestCase):
    def test_multiple_candidates_and_holes(self):
        image = rings()
        region = np.ones(image.shape[:2], bool)
        net = torch.nn.Linear(4, 1)
        with torch.no_grad():
            net.weight.copy_(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
            net.bias.fill_(-0.5)
        solid, hollow, learned = out.Outsize(net, region, 70, 0).options(image)
        np.testing.assert_array_equal(learned, hollow)
        for x in (80, 240):
            self.assertTrue(solid[80, x])
            self.assertFalse(learned[80, x])
            self.assertTrue(learned[80, x + 36])
        self.assertFalse(solid[80, 160])

    def test_region_and_size_limits(self):
        image = rings()
        region = np.zeros(image.shape[:2], bool)
        region[:, :160] = True
        rows = out.edged(image, region)
        self.assertTrue(rows)
        self.assertTrue(all(c[:, 0, 0].max() < 160 for _, c in rows))
        model = out.Outsize(None, region, rows[0][0], 0)
        self.assertFalse(model.predict(image).any())
        self.assertIsNone(out.Outsize.learn(None, None, [], [], 7))

    def test_flat_crop_features(self):
        im = np.full((24, 36, 3), 120, "B")
        c = np.array([[[1, 1]], [[1, 20]], [[30, 20]], [[30, 1]]], np.int32)
        _, _, f = out.outfeatures(im, [(1, c)], c)
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(f[:, :, 2].max(), 1)
        self.assertFalse(f[:, :, 0].any())

    def test_learning_from_provisional_masks(self):
        x = np.random.default_rng(42).standard_normal((300, 4)).astype("f")
        labels = x[:, 0] > 0
        state = torch.random.get_rng_state()
        net = out.train([(x, labels)], 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        predicted = net(torch.tensor(x)).detach().numpy()[:, 0] > 0
        self.assertGreater((labels == predicted).mean(), 0.95)


class IntegrationTest(unittest.TestCase):
    def test_inventory_path_omits_grid_only_when_qualified(self):
        from types import SimpleNamespace

        from normal_parts import (
            shared_extras,
            shared_lengths,
            shared_roaming,
            shared_secondspan,
            shared_subtypes,
        )

        def mark(i):
            return SimpleNamespace(predict=lambda image: np.arange(8) == i)

        detail = SimpleNamespace(options=lambda image: [("network", np.arange(8) == 1)])
        prior = mark(0)
        prior.base = SimpleNamespace(detail=detail)
        moving = shared_roaming.AdaptiveInspector(prior, mark(2))
        types = shared_subtypes.Inspector(moving, mark(3))
        inventory = shared_extras.Inspector(types, mark(4))
        lengths = shared_lengths.Inspector(inventory, mark(5))
        base = shared_secondspan.Inspector(lengths, mark(6))
        np.testing.assert_array_equal(
            out.Inspector(base, mark(7)).predict(None), np.arange(8) > 0
        )
        np.testing.assert_array_equal(
            out.Inspector(base, None).predict(None), base.predict(None)
        )
