from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.extension_fit import align
from normal_parts.insert_outline import Outline
from normal_parts.textured_insert import Insert, insert


class InsertOutlineTests(TestCase):
    def test_synthetic_repeatability_and_range(self):
        image = np.zeros((64, 64, 3), np.uint8)
        x, m = insert(image, np.random.default_rng(42))
        xx, mm = insert(image, np.random.default_rng(42))
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(m, mm)
        self.assertTrue(0 < m.sum() < m.size)
        self.assertEqual(x.dtype, np.uint8)
        self.assertTrue(x[m > 0].mean() > 0)
        self.assertFalse(image.any())

    def test_background_label_is_never_selected(self):
        net = Mock()
        raw = np.full((48, 48), -1.0, dtype="f")
        raw[20:28, 20:28] = 5
        net.raw.return_value = raw
        model = Insert(net, {"high": [0.0, 0.0, 0.0]})
        mask = model.masks(np.zeros((96, 96, 3), np.uint8))["11_0"]
        self.assertTrue(mask[48, 48])
        self.assertFalse(mask[0, 0])

    def test_ambiguous_shape_uses_visible_extension(self):
        body = np.zeros((41, 41), bool)
        body[17:24, 11:30] = True
        diff = body.astype("f")
        diff[20, 30:40] = 1
        model = SimpleNamespace(body=body, diff=diff, limits={"contrast": 1.0})
        im = np.zeros((41, 41, 3), np.uint8)
        im[20, 1:11] = 255
        _, mat, quality = align(body, im, model)[0.15]
        self.assertGreater(quality, 0.95)
        self.assertLess((mat @ [36, 20, 1])[0], 10)

    def test_joint_prefers_color_only_when_requested(self):
        shape, network = Mock(), Mock()
        shape.limits = {"area": 20, "contrast": 1}
        proposal = np.eye(20, dtype=bool)
        color = ~proposal
        network.masks.return_value = {"11_0": proposal}
        shape.masks.return_value = {"0.15_0.6_0.05": color}
        with patch("normal_parts.insert_outline.align", return_value={}):
            result = Outline(shape, network).masks(None)
        self.assertIs(result["joint"], proposal)
        self.assertIs(result["prefer"], color)
