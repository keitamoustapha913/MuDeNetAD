import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_tile_texture import Limit, Texture, component, tiles


class TileTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((12, 16), bool)
        self.mask[:2] = False
        self.im = np.zeros((48, 64, 3), np.uint8)
        self.blank = np.zeros((48, 64), bool)
        self.high = np.zeros(self.mask.shape, "f")
        self.high[5:8, 5:8] = 9
        self.ref = SimpleNamespace(masks=[self.mask], model=None)
        self.model = Texture(self.ref, [None], [[Limit(3, 9), Limit(3, 5)]])
        self.scores = np.stack([self.high[self.mask]] * 2)

    def test_constant_image(self):
        result = tiles(self.im)
        self.assertEqual(result.shape, (12, 16, 27))
        self.assertTrue(np.isfinite(result).all())

    def test_calibrate_and_exclude_outside(self):
        self.high[:2] = 100
        self.high[10, 12] = 7
        self.assertEqual(component(self.high, self.mask, 4).sum(), 9)
        limit = Limit.learn(self.mask, [self.high, np.zeros_like(self.high)])
        self.assertIsNone(limit.check(self.mask, self.high))

    @patch("normal_parts.site_tile_texture.tilemap")
    def test_larger_support_needed_for_new_alarm(self, score):
        score.return_value = self.scores
        result = self.model.options(self.im, self.blank)
        self.assertEqual([int(v.sum()) for v in result], [0, 0, 144, 0])
        self.assertFalse(self.blank.any())

    @patch("normal_parts.site_tile_texture.probabilities")
    @patch("normal_parts.site_tile_texture.tilemap")
    def test_narrow_only_when_material_remains(self, score, prob):
        score.return_value = self.scores
        prior = self.mask.repeat(4, 0).repeat(4, 1)
        prob.return_value = np.zeros((*self.mask.shape, 2))
        self.assertIs(self.model.options(self.im, prior)[-1], prior)
        score.assert_not_called()
        prob.return_value[:, :, 0] = 1
        result = self.model.options(self.im, prior)
        self.assertIs(result[0], prior)
        self.assertEqual(result[-1].sum(), 144)

    def test_no_regions(self):
        self.assertIsNone(Texture.learn(None, None, None, 7))
