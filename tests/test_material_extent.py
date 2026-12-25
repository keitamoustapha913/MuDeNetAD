import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np
import torch

from normal_parts.material_extent import MaterialExtent, train
from normal_parts.material_field_check import compare
from normal_parts.shared_inventory import SharedInventory


class MaterialExtentTests(unittest.TestCase):
    def setUp(self):
        self.region = np.zeros((128, 256), bool)
        self.region[14:114, 139:239] = True
        self.other = self.region[:, ::-1].copy()
        self.image = np.zeros((*self.region.shape, 3), "uint8")
        edge = self.region & (
            cv.erode(self.region.astype("uint8"), np.ones((3, 3), "uint8")) == 0
        )
        self.visible = self.region.astype("f")
        self.model = MaterialExtent(
            lambda im: self.visible,
            self.region,
            self.region,
            edge,
            self.other,
            retreat=3,
            spill=400,
            core=50,
            hole=90,
        )

    def test_retreat_requires_displacement_around_the_boundary(self):
        self.visible[14:25] = 0
        self.assertIsNone(self.model.predict(self.image))
        self.visible.fill(0)
        self.visible[24:104, 149:229] = 1
        mask, event = self.model.predict(self.image)
        self.assertEqual(event, "material_retreat")
        np.testing.assert_array_equal(mask, self.region & (self.visible == 0))
        self.visible.fill(0)
        self.visible[self.other] = 1
        self.assertIsNone(self.model.predict(self.image))
        self.assertIsNone(self.model.detail(self.image))

    def test_only_connected_spill_with_confident_core_is_kept(self):
        self.visible[30:50, 30:50] = 0.8
        self.visible[70:80, 40:50] = 0.8
        self.assertIsNone(self.model.predict(self.image))
        self.assertIsNone(self.model.detail(self.image))
        self.visible[30:40, 30:40] = 1
        mask, event = self.model.detail(self.image)
        self.assertEqual(event, "material_spill")
        self.assertEqual(mask.sum(), 400)
        self.assertFalse(mask[75, 45])
        self.visible[50:52, 30:50] = 0.7
        self.assertEqual(self.model.predict(self.image)[0].sum(), 440)

    def test_small_holes_and_edge_gaps_do_not_trigger_detail(self):
        self.visible[14:20, 150:190] = 0
        self.visible[60:69, 180:190] = 0
        self.assertIsNone(self.model.detail(self.image))
        self.visible[69, 180:190] = 0
        mask, event = self.model.detail(self.image)
        self.assertEqual(event, "material_gap")
        self.assertEqual(mask.sum(), 100)

    def test_primary_and_fallback_order_and_relation_control(self):
        detector = SharedInventory.__new__(SharedInventory)
        detector.material_extents = (self.model,)
        existing = np.zeros_like(self.visible)
        detector.primary = Mock(return_value=(existing, ["existing"]))
        self.visible[30:60, 30:60] = 1
        self.assertEqual(detector.predict(self.image)[1], ["material_spill"])
        detector.primary.assert_not_called()
        self.assertEqual(detector.predict(self.image, relations=False)[1], ["existing"])
        self.visible[30:60, 30:60] = 0
        self.visible[60:75, 180:190] = 0
        self.assertEqual(detector.predict(self.image)[1], ["existing"])
        detector.primary.return_value = (existing, [])
        self.assertEqual(detector.predict(self.image)[1], ["material_gap"])
        self.assertEqual(detector.predict(self.image, relations=False)[1], [])

    def test_training_is_repeatable_and_needs_both_classes(self):
        data = np.random.default_rng(42).integers(
            0, 256, (4, *self.image.shape), dtype="uint8"
        )
        self.assertIsNone(train(data, self.region & False, 7, steps=1))
        self.assertIsNone(train(data, self.region | True, 7, steps=1))
        before = torch.random.get_rng_state()
        a, b = [train(data, self.region, 7, steps=2)(data[0]) for _ in range(2)]
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        np.testing.assert_array_equal(a, b)
        self.assertTrue(((a >= 0) & (a <= 1)).all())

    def test_exchange_control_keeps_shapes_inside_the_region(self):
        held = np.stack([self.image.copy() for _ in range(3)])
        held[:, self.other] = 255
        model = Mock()
        model.predict.side_effect = lambda im, seed: (im[:, :, 0] > 128) & self.region
        for square in (True, False):
            rows = compare(
                model, held, self.region, self.other, 7, radius=17, square=square
            )
            self.assertEqual(rows["other"]["mean_dice"], 1)
            self.assertEqual(rows["same"]["mean_dice"], 0)
