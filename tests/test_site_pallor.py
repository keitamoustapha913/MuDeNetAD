import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_pallor import Pallor, Profile, features, outline


class PallorTest(unittest.TestCase):
    def test_loss_of_color_at_equal_brightness(self):
        image = np.full((31, 31, 3), [20, 120, 240], dtype="B")
        image[13:18, 13:18] = 240
        x, y = features(image)
        self.assertAlmostEqual(x[15, 15, 2], x[0, 0, 2])
        self.assertEqual(y[15, 15], 0)
        self.assertGreater(x[15, 15, 0], 0.5)

    def test_seeds_must_coincide(self):
        fields = np.zeros((3, 4, 4))
        fields[0, 0, 0] = fields[1, 0, 0] = fields[2, 0, 1] = 1
        profile = Profile(None, None, None, np.zeros(3), np.zeros_like(fields), None)
        profile.maps = Mock(return_value=fields)
        masks = profile.seeds(None)
        self.assertTrue(masks[-2][0, 0])
        self.assertFalse(masks[-1].any())

    def test_reject_disconnected_detail_and_clip(self):
        distance = np.zeros((12, 12))
        distance[1:4, 1:4] = distance[6:9, 6:9] = 10
        seed = np.zeros_like(distance, bool)
        seed[2, 2] = True
        mask = np.ones_like(seed)
        mask[:2] = False
        result = outline(distance, seed, mask)
        self.assertEqual(result.sum(), 6)
        self.assertTrue(result[2, 2])

    def test_healthy_limits_and_rng(self):
        images = np.random.default_rng(16).integers(0, 256, (9, 16, 16, 3), dtype="B")
        state = torch.get_rng_state()
        model = Profile.learn(np.ones((16, 16), bool), images[:7], images[7:], 7)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(len(model.bank), 7)
        for im in images:
            self.assertFalse(any(m.any() for m in model.seeds(im)))

    @patch("normal_parts.site_pallor.registered")
    def test_map_back_to_observation(self, registered):
        registered.return_value = [(None, (3, 4))]
        p = Mock()
        p.mask = np.ones((2, 2), bool)
        p.distance.return_value = np.ones((2, 2))
        p.seeds.return_value = [p.mask] * 5
        model = Pallor(None, [p])
        prior = np.zeros((12, 12), bool)
        m = model.options(None, prior)[-1]
        self.assertTrue(m[4:6, 3:5].all())
        self.assertEqual(m.sum(), 4)
        self.assertTrue(all(x is m for x in model.options(None, m)))
        registered.assert_called_once()
