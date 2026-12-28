import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.site_border_link import BorderLink
from normal_parts.site_span_texture import SpanTexture, centered, patches, spanning


class SpanTextureTest(unittest.TestCase):
    def test_constant_brightness_shift(self):
        image = np.arange(75, dtype="B").reshape(5, 5, 3)

        def features(im):
            return centered(patches(im, 1).reshape(25, -1))

        torch.testing.assert_close(features(image), features(image + 60))

    def test_disconnected_fragments_cannot_establish_presence(self):
        field = np.zeros((8, 20))
        field[1, :10] = 1
        field[4, 10:] = 1
        self.assertFalse(spanning(field).any())
        field[6, :16] = 1
        np.testing.assert_array_equal(spanning(field).sum(), 16)

    @patch("normal_parts.site_span_texture.interval", return_value=(2, 10))
    def test_vertical_supports_and_true_absence(self, _):
        im = np.zeros((12, 5, 3), "B")
        bridge = Mock(axis=1, orient=lambda a: a.transpose(1, 0, 2))
        prior = np.ones(im.shape[:2], bool)
        model = SpanTexture(lambda x: torch.zeros(len(x)), 1)
        self.assertIs(model.refine(bridge, im, prior), prior)
        model.net = lambda x: torch.ones(len(x))
        expected = prior.copy()
        expected[:2] = expected[10:] = False
        np.testing.assert_array_equal(model.refine(bridge, im, prior), expected)

    @patch("normal_parts.site_border_link.reach", return_value=np.ones(2))
    def test_only_recheck_missing(self, _):
        im = np.zeros((12, 5, 3), "B")
        prior = np.ones(im.shape[:2], bool)
        link = BorderLink(Mock(), np.ones(2), Mock())
        link.bridge.options.return_value = {"type": prior}
        self.assertIs(link.predict(im), prior)
        link.texture.refine.assert_not_called()
        link.bridge.options.return_value = {"missing": prior}
        link.predict(im)
        link.texture.refine.assert_called_once_with(link.bridge, im, prior)
