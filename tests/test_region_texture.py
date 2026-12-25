import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.region_texture import RegionTexture, train
from normal_parts.shared_inventory import SharedInventory


class RegionTextureTests(unittest.TestCase):
    def test_core_must_exceed_normal_area_and_expands_only_within_region(self):
        values = np.zeros((32, 32), "f")
        area = np.ones_like(values, bool)
        area[:5] = False
        values[:15, 5:15] = 2
        values[8:10, 8:10] = 5
        values[24:26, 24:26] = 6
        model = RegionTexture(lambda image: values, area, 4)
        self.assertIsNone(model.predict(None))
        values[10, 8] = 5
        mask = model.predict(None)
        self.assertEqual(mask.sum(), 100)
        self.assertTrue(mask[5:15, 5:15].all())

    def test_refine_only_overlapping_material_alerts(self):
        model = SharedInventory.__new__(SharedInventory)
        mask = np.eye(10, dtype=bool)
        texture = Mock()
        texture.predict.return_value = mask
        model.region_textures = (texture,)
        score = np.zeros_like(mask, dtype="f")
        result = (score, ["misplaced_material"])
        model.primary = Mock(return_value=result)
        self.assertIs(model.predict(None), result)
        score[0, 0] = 1
        self.assertIs(model.predict(None, relations=False), result)
        new, names = model.predict(None)
        self.assertEqual(names, ["region_texture"])
        np.testing.assert_array_equal(new > 0, mask)
        result[1][:] = ["local_damage"]
        self.assertIs(model.predict(None), result)
        self.assertEqual(texture.predict.call_count, 2)

    def test_fit_with_touching_image_edges_and_odd_dimensions(self):
        target = np.zeros((43, 81), bool)
        target[:, :40] = True
        image = np.zeros((*target.shape, 3), "uint8")
        image[~target] = 220
        self.assertIsNone(train([image], target, ~target & False, 42))
        state = torch.get_rng_state()
        field = train([image], target, ~target, 42, steps=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        logits = field(image)
        self.assertEqual(logits.shape, target.shape)
        self.assertTrue(np.isfinite(logits).all())
