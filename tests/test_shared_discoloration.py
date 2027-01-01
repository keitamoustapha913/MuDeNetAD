import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_discoloration import (
    Discoloration,
    features,
    moments,
    opponent,
    train,
)


class DiscolorationTest(unittest.TestCase):
    def test_masked_moments(self):
        images = np.array(
            [[[[20, 40, 100], [20, 20, 20]]], [[[0, 0, 0], [40, 40, 40]]]], dtype="f"
        )
        masks = np.array([[[1, 1]], [[0, 1]]], bool)
        mean, sd = moments(images, masks)
        np.testing.assert_allclose(mean[0, 0], opponent(images[0])[0, 0])
        np.testing.assert_allclose(sd[0, 0], 0)
        np.testing.assert_allclose(sd[0, 1], [0, 0, 10])

    def test_masked_features_ignore_excluded_pixels(self):
        x = np.ones((16, 16, 3), "f") * 100
        region = np.ones(x.shape[:2], bool)
        region[:, 8:] = False
        ref = moments(x[None], region[None])
        x[:, 8:, 1] += 80
        np.testing.assert_allclose(features(x, region, *ref), 0)

    def test_artificial_shift(self):
        x = np.ones((12, 12, 12, 3), "f") * 110
        masks = np.ones(x.shape[:3], bool)
        refs = [moments(x, masks)]
        state = torch.get_rng_state()
        net = train(x, masks, [0] * len(x), refs, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        model = Discoloration(None, refs, net, 0, np.zeros(2))
        _, normal = model.maps(x[0], masks[0], 0)
        x[0, :, :, 1] += 70
        _, shifted = model.maps(x[0], masks[0], 0)
        self.assertGreater(shifted.mean(), normal.mean() + 0.5)
        self.assertIsNone(Discoloration.learn(None, [], [], 42))

    @patch("normal_parts.shared_discoloration.locate")
    def test_preserve_external_alarm(self, locate):
        x = np.ones((80, 80, 3), "B")
        body = np.zeros((20, 20), "B")
        body[6:14, 6:14] = 1
        context = SimpleNamespace(
            context=body > 0, local_limit=1, limit=1, scores=lambda _: (0, 0, 0, 0, 0)
        )
        parts = SimpleNamespace(
            model=context,
            body=body,
            net=None,
            low=0,
            high=2,
            surrounding=lambda _: body,
        )
        model = Discoloration(parts, [], None, 0, np.ones(2))
        prior = np.zeros((80, 80), bool)
        prior[1, 1] = True
        locate.return_value = (np.ones((1, 2)), np.ones(1))
        with patch.object(model, "maps", return_value=(body, body)):
            result = model.options(x, prior)
        self.assertFalse(result["network"][1, 1])
        self.assertTrue(result["complete"][1, 1])
        self.assertTrue(result["complete"][40, 40])
        self.assertEqual(prior.sum(), 1)
