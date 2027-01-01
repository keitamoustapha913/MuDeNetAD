import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_arcs import (
    ANGLES,
    Arcs,
    evidence,
    locate,
    project,
    sample,
    smooth,
    train,
)


class ArcTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((100, 100, 3), "B")
        self.xy = np.array([[45.0, 60.0]])
        self.fields = np.full((1, 1, 33, ANGLES), 40, "B")
        self.fields[:, :, 13:24] = 180

    def test_samples_origin_and_directions(self):
        self.image[60, 45:55] = 200
        a = sample(self.image, self.xy, 33)
        self.assertTrue((a[0, 0] == 200).all())
        self.assertEqual(a[0, 8, 0], 200)
        self.assertEqual(a[0, 8, ANGLES // 2], 0)

    def test_wrap_across_angle_zero(self):
        a = np.zeros(ANGLES)
        a[-1] = 1
        self.assertAlmostEqual(smooth(a, 1)[0], 1 / 3)
        mask = project((100, 100), self.xy[0], (13, 24), smooth(a, 2) > 0)
        self.assertTrue(mask[60, 65])
        self.assertFalse(mask[60, 45])
        self.assertFalse(mask[60, 25])

    def test_center_and_arc_are_disjoint(self):
        center = project((100, 100), self.xy[0], (13, 24))
        ring = project((100, 100), self.xy[0], (13, 24), np.ones(ANGLES, bool))
        self.assertTrue(center[60, 45])
        self.assertFalse((ring & center).any())

    def test_learn_missing_material_and_preserve_rng(self):
        state = torch.get_rng_state()
        net = train(self.fields, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        broken = self.fields.copy()
        broken[:, :, :, 32:70] = 40
        prob, _, _ = evidence(net, broken)
        self.assertLess(prob[0, 0, 0], 0.1)
        self.assertGreater(prob[0, 0, 40], 0.9)

    def test_preserve_other_warnings(self):
        model = Arcs(None, 33, (13, 24), None, (1.0, 1.0, 1.0))
        prior = np.eye(100, dtype=bool)
        self.assertIs(model.options(self.image, prior)["complete"], prior)
        self.assertIsNone(Arcs.learn(None, [], [], 42))

    @patch("normal_parts.shared_arcs.roaming.dense")
    def test_skip_incomplete_inventory(self, dense):
        moving = SimpleNamespace(count=4, net=None, template=np.zeros((13, 13)))
        model = SimpleNamespace(types=SimpleNamespace(moving=moving))
        dense.return_value = np.zeros((1, 2)), np.zeros((1, 2, 2))
        self.assertIsNone(locate(self.image, model, 33))
