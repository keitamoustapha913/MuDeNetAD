import unittest
from dataclasses import replace

import numpy as np

from normal_parts.shared_thick_parts import Inspector, discover, learn, measure, paired


class ThickPartsTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((80, 150), "B")
        self.x[20:60, 10:31] = 200
        self.x[20:60, 119:140] = 200
        self.x[38:42, 30:120] = 180
        self.im = np.repeat(self.x[:, :, None], 3, axis=2)
        self.p = measure(self.im, self.x, 100, 9)

    def test_scale_and_rejection(self):
        self.assertFalse(paired(self.x, 100, 1))
        self.assertTrue(paired(self.x, 100, 9))
        self.assertIsNotNone(discover([self.x], [self.x])[2])
        self.assertIsNone(discover([self.x], [np.zeros_like(self.x)])[2])

    def test_rotation(self):
        q = measure(np.rot90(self.im), np.rot90(self.x), 100, 9)
        np.testing.assert_allclose(q.widths, self.p.widths)
        self.assertAlmostEqual(q.span, self.p.span)
        self.assertAlmostEqual(q.density, self.p.density)

    def test_local_and_global(self):
        model = Inspector([self.p], lambda p: 40.0)

        def mask(p):
            return model.mask(p, self.x.shape)

        self.assertFalse(mask(self.p).any())
        self.assertTrue(mask(0).all())
        self.assertFalse(mask(1).any())
        self.assertTrue(mask(replace(self.p, span=10)).all())
        missing = mask(replace(self.p, density=0))
        self.assertTrue(missing[40, 75])
        self.assertFalse(missing[40, 15])
        wrong = mask(replace(self.p, widths=np.array([20.0, 40.0])))
        self.assertTrue(wrong[24, 20])
        self.assertFalse(wrong[24, 129])

    def test_color_prediction(self):
        parts = [
            replace(self.p, color=np.eye(3)[i], widths=np.full(2, 20.0 + 20 * i))
            for i in range(3)
        ]
        predict = learn(parts, 42)
        np.testing.assert_allclose([predict(p) for p in parts], [20, 40, 60], atol=1)
