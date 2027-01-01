import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_bleed import Inspector, Surface, nearby
from normal_parts.shared_bulk import Bulk


class SurfaceTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((50, 50, 3), "B")
        self.warning = np.zeros((50, 50), bool)
        self.warning[5:15, 5:15] = True
        self.color = np.zeros_like(self.warning)
        self.color[7:13, 7:13] = True
        raw = self.warning.copy()
        raw[33, 22] = True
        detail = SimpleNamespace(
            options=lambda image: {"network": self.color, "raw": raw}
        )
        self.model = Surface(Bulk(50, 100, 4, 6), [np.s_[:, :]], detail)

    def test_refine_stain_with_supported_rim(self):
        z = self.model.options(self.image, self.warning)["complete"]
        self.assertEqual(z.sum(), 64)
        self.assertFalse(z[33, 22])
        self.assertEqual(self.warning.sum(), 100)

    def test_keep_extra_object_beside_ordinary_body(self):
        self.image[20:30, 20:30, 1] = 180
        out = self.model.options(self.image, self.warning)
        np.testing.assert_array_equal(out["complete"], self.warning)
        self.assertEqual(out["unrestricted"].sum(), 64)

    def test_expand_confirmed_color_mask(self):
        self.image[20:30, 20:30, 1] = 180
        self.assertEqual(
            self.model.options(self.image, self.color)["complete"].sum(), 64
        )

    def test_keep_nearby_fragments_and_large_inventory(self):
        pr = self.warning.copy()
        pr[16, 16] = True
        pr[45, 45] = True
        z = nearby(pr, 100, 4)
        self.assertTrue(z[16, 16])
        self.assertFalse(z[45, 45])
        self.assertIs(nearby(pr, 40, 4), pr)

    def test_empty_and_disabled(self):
        empty = np.zeros_like(self.warning)
        self.assertIs(self.model.options(self.image, empty)["complete"], empty)
        base = SimpleNamespace(predict=lambda im: self.warning)
        self.assertIs(Inspector(base, None).predict(self.image), self.warning)
        self.assertEqual(Inspector(base, self.model).predict(self.image).sum(), 64)
