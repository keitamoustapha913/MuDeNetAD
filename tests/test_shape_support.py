import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shape_support import ShapeSupport


class ShapeSupportTests(unittest.TestCase):
    def test_decision_depends_on_span(self):
        model = ShapeSupport()
        im = np.zeros((100, 100, 3), "uint8")
        obs = SimpleNamespace(start=10, middle=np.zeros((100, 80)))
        shape = np.zeros((100, 80), bool)
        shape[10:15, :] = True
        with patch.object(model, "support", return_value=shape):
            model.calibrate([im], [obs])
            self.assertAlmostEqual(model.minimum, 0.8)
            self.assertTrue(model.present(im[:, 10:90]).any())
            shape[:, 60:] = False
            self.assertIsNone(model.present(im[:, 10:90]))

    def test_support_ignores_chroma_and_recovers_original_size(self):
        torch.set_num_threads(1)
        model = ShapeSupport()
        im = np.zeros((105, 153, 3), "uint8")
        im[:, :, 0] = 255
        gray = np.full_like(im, 29)
        np.testing.assert_array_equal(model.gray(im), model.gray(gray))
        np.testing.assert_array_equal(model.support(im), model.support(gray))
        self.assertEqual(model.support(im).shape, im.shape[:2])

    def test_no_training_crop_without_visible_material(self):
        im = np.zeros((120, 120, 3), "uint8")
        obs = SimpleNamespace(start=0, middle=np.zeros(im.shape[:2]))
        self.assertIsNone(ShapeSupport.learn([im], [obs], 42))

    def test_variable_width_generator(self):
        torch.set_num_threads(1)
        im = np.zeros((120, 145, 3), "uint8")
        im[50:60] = 255
        obs = SimpleNamespace(start=4, middle=im[:, 4:137, 0])
        model = ShapeSupport.learn(iter([im]), [obs], 42, steps=2)
        self.assertEqual(model.support(im).shape, im.shape[:2])
