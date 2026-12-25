import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.material_field import MaterialField, describe, expand
from normal_parts.shared_inventory import SharedInventory


class MaterialFieldTests(unittest.TestCase):
    def setUp(self):
        self.images = np.random.default_rng(42).integers(
            20, 200, (24, 108, 132, 3), dtype="uint8"
        )
        self.part = np.zeros((108, 132), bool)
        self.part[12:96, 12:120] = True

    def test_no_region_or_no_interior_abstains(self):
        for parts in ([], [np.zeros_like(self.part)]):
            self.assertIsNone(MaterialField.learn(self.images, self.images[:2], parts))

    def test_response_is_local_and_calibration_uses_normal_maximum(self):
        val = self.images[-4:]
        field = MaterialField.learn(self.images[:-4], val, [self.part])
        self.assertEqual(field.center.shape, (9, 11, 24))
        self.assertEqual(field.center.shape, describe(val[0], field.width).shape)
        self.assertFalse(field.inside[0].any())
        self.assertTrue(field.inside[4, 5])
        self.assertTrue(np.isfinite(field.precision).all())
        for image in val:
            self.assertIsNone(field.predict(image))
        changed = val[0].copy()
        changed[24:84, 36:96] = 0
        mask = field.predict(changed, refine=False)
        self.assertTrue(mask[50, 60])
        self.assertFalse(mask[0].any())

    def test_expansion_keeps_seed_and_respects_distance(self):
        image = np.full((100, 100, 3), 170, "uint8")
        image[20:80, 20:80] = 70
        core = np.zeros(image.shape[:2], bool)
        core[40:60, 40:60] = True
        mask = expand(image, core, 12, 42)
        self.assertTrue(mask[core].all())
        self.assertFalse(mask[:25].any())
        np.testing.assert_array_equal(mask, expand(image, core, 12, 42))
        small = np.zeros_like(core)
        small[7, 7] = True
        np.testing.assert_array_equal(expand(image, small, 12, 42), small)

    def test_existing_decisions_and_gap_masks_have_priority(self):
        model = object.__new__(SharedInventory)
        model.seed = 7
        model.material_field = Mock()
        image = self.images[0]
        zeros = np.zeros(self.part.shape, "f")
        model.primary = Mock(return_value=(zeros, ["inventory_mismatch"]))
        self.assertEqual(model.predict(image)[1], ["inventory_mismatch"])
        model.primary.return_value = (zeros, [])
        gap = Mock()
        gap.predict.return_value = self.part
        model.gap_surfaces = (gap,)
        self.assertEqual(model.predict(image)[1], ["gap_surface"])
        model.material_field.predict.assert_not_called()
        gap.predict.return_value = None
        model.material_field.predict.return_value = self.part
        score, events = model.predict(image)
        self.assertEqual(events, ["material_field"])
        np.testing.assert_array_equal(score > 0, self.part)
