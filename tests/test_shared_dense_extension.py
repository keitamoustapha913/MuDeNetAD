import unittest

import numpy as np
import torch

from normal_parts import shared_dense_extension as model


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.full((49, 88), 25, "B")
        self.x[19:30, 4:40] = 200
        self.x[23:26, 40:73] = 90

    def test_learn_span_from_majority(self):
        self.assertEqual(model.span(np.stack([self.x, self.x, self.x * 0])), (40, 73))

    def test_absent_extension(self):
        with self.assertRaises(ValueError):
            model.span(np.zeros((3, 49, 88), "B"))

    def test_short_tip(self):
        self.x[:, 58:] = 25
        self.x[:, 50] = 25
        mask = model.outline(self.x, (40, 73), False)
        self.assertEqual(mask.sum(), 15 * 5)
        self.assertFalse(mask[:, :58].any())

    def test_bent_tip_ignores_detached_clutter(self):
        self.x[13:25, 58:60] = 90
        self.x[4:8, 51:59] = 100
        out = model.outline(self.x, (40, 73), True)
        self.assertTrue(out[14, 59])
        self.assertFalse(out[6, 54])
        self.assertFalse(model.outline(self.x, (40, 73), True, False)[14, 59])

    def test_projection(self):
        m = np.zeros((49, 88), bool)
        m[24, 50] = True
        a = np.array([[1.0, 0.0, -10.0], [0.0, 1.0, -5.0]])
        projected = model.project(m, a, (64, 96))
        self.assertEqual(projected.sum(), 1)
        self.assertTrue(projected[29, 60])

    def test_pose_points_to_broader_end(self):
        m = np.zeros((50, 64), bool)
        m[20:25, 12:38] = True
        m[15:30, 12:15] = True
        (a,) = model.poses(m)
        self.assertLess(a[0, 0], -0.99)
        self.assertEqual(list(model.poses(m & False)), [])

    def test_angles_can_only_lower_margin_and_fit_preserves_rng(self):
        x = np.stack([self.x] * 3)
        rng = torch.get_rng_state()
        net = model.fit(x, (40, 73), 7, steps=2)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        single, robust, bent = model.scores(net, x, (40, 73))
        self.assertTrue(np.all(robust <= single))
        self.assertEqual(bent.shape, (3,))
