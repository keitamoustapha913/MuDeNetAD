import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_material_outline import Inspector, Material, Review, variation


class MaterialOutlineTests(unittest.TestCase):
    def setUp(self):
        self.inside = np.zeros((24, 32), bool)
        self.inside[6:18, 6:26] = True
        self.zone = np.zeros_like(self.inside)
        self.zone[1:23, 1:31] = True
        self.part = Material(1, self.inside, self.zone, 0.6, 0.35, 1.0, 4)
        self.field = np.full(self.zone.shape, 4.0)
        self.prob = np.zeros((*self.zone.shape, 2), "f")
        self.prob[:, :, 1] = self.inside
        self.prob[:, :, 0] = ~self.inside

    def test_constant_region_has_no_variation(self):
        x = np.ones((20, 16, 5), "f")
        self.assertFalse(variation(x).any())
        x[7:11, :, 1] = 8
        self.assertGreater(variation(x).max(), 0)

    def test_minimum_support_includes_validation(self):
        probs = np.stack([self.prob[:, :, 1] * v for v in [1, 0.75, 0.5]])
        field = np.stack([self.field] * 3)
        field[-1, 8:10, 8:10] = 0
        part = Material.learn(1, self.inside, probs, field, 2)
        self.assertAlmostEqual(part.support, 0.5)
        self.assertEqual(part.largest, 4)
        self.assertEqual(part.smooth, 4)

    def test_texture_requires_strictly_larger_connected_area(self):
        self.field[9:11, 10:12] = 0
        self.field[:5, :5] = 0
        self.assertIsNone(self.part.unusual(self.field))
        self.field[11, 11] = 0
        out = self.part.unusual(self.field)
        self.assertTrue(out[13, 11])
        self.assertFalse(out[14, 11])
        self.assertFalse(out[:5, :5].any())

    def test_foreign_mixture_keeps_existing_outline(self):
        result = self.part.refine(self.zone, self.prob[:, :, ::-1], self.field * 0)
        self.assertTrue(all(v is self.zone for v in result.values()))

    def test_joint_prefers_unusual_patch_when_present(self):
        out = self.part.refine(self.zone, self.prob, self.field)
        self.assertIs(out["joint"], out["learned"])
        self.assertLess(out["joint"].sum(), self.zone.sum())
        self.field[8:12, 9:13] = 0
        out = self.part.refine(self.zone, self.prob, self.field)
        self.assertIs(out["joint"], out["texture"])
        self.assertEqual(out["joint"].sum(), 64)

    def test_unrelated_warning_bypasses_network(self):
        net = Mock()
        base = Mock()
        base.predict.return_value = self.inside
        model = Inspector(base, Review(net, None, None, [self.part]))
        self.assertIs(model.predict(None), self.inside)
        net.assert_not_called()
