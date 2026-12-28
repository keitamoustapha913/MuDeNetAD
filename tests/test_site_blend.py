import unittest

import numpy as np
import torch

from normal_parts.site_blend import Blend, evidence, fit, outline


class BlendTest(unittest.TestCase):
    def test_partial_change_preserves_end_and_excludes_occlusion(self):
        material = np.zeros((40, 16), bool)
        material[3:36, 2:14] = True
        visible = np.ones_like(material)
        visible[10:20, 6:9] = False
        prior = np.zeros_like(material)
        prior[5:17, 5:8] = True
        expected = visible & material
        expected[17:] = False
        for sign in (1, -1):
            m, v, p, y = [a[::sign] for a in (material, visible, prior, expected)]
            np.testing.assert_array_equal(outline(p, v, m, False), y)
            np.testing.assert_array_equal(outline(p.T, v.T, m.T, True), y.T)

    def test_full_extent(self):
        m = np.ones((41, 12), bool)
        p = np.zeros_like(m)
        p[2:-2, 4] = True
        np.testing.assert_array_equal(outline(p, m, m, False), m)

    def test_interior_and_empty_warnings_are_unchanged(self):
        m = np.ones((41, 12), bool)
        p = np.zeros_like(m)
        self.assertIs(outline(p, m, m, False), p)
        p[12:20, 3] = True
        self.assertIs(outline(p, m, m, False), p)
        self.assertIs(outline(p, m, ~m, False), p)

    def test_missing_and_mixed_material_are_distinct(self):
        r = np.stack([np.full((10, 3), v, "f") for v in (80, 180)])
        s = np.ones_like(r)
        p = r[0].copy()
        p[:5] = r[1, :5]
        x = [evidence(z, r, s) for z in (r[0], p, np.zeros_like(p))]
        self.assertEqual(x[1][2], 0)
        self.assertGreater(x[2][2], 0)
        self.assertGreater(x[1][0], x[0][0])
        for seed in (42, 7):
            net = fit(x, [0, 1, 0], seed)
            self.assertEqual(
                (net(torch.tensor(np.stack(x))) > 0).flatten().tolist(),
                [False, True, False],
            )

    def test_missing_dependencies(self):
        self.assertIsNone(Blend.learn(None, None, [], [], 42))
