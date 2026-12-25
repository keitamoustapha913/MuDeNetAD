import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_break import ZoneBreak, complete, example, fit, sign, transform


class BreakTests(unittest.TestCase):
    def setUp(self):
        z = np.zeros((112, 112, 2), "f")
        z[49:63, 30:65, 0] = 1
        z[55:57, 65:90, 1] = 1
        z[45:67, 30:36, 0] = 1
        y, x = np.nonzero(z.any(2))
        pts = np.column_stack([x, y])
        self.item = z, pts, z[y, x, 0] > 0, x - x.mean(), y - y.mean()

    def test_alignment_is_independent_of_translation_and_rotation(self):
        c = np.array([50, 80])
        for a in [np.array([3, 4]), np.array([-4, 3])]:
            mat = transform(c, a)
            np.testing.assert_allclose(mat @ np.r_[c, 1], [32, 56])
            np.testing.assert_allclose(mat @ np.r_[c + a, 1], [37, 56])

    def test_hidden_pixels_are_on_the_aligned_side(self):
        for side in (-1, 1):
            x, y = example(self.item, np.random.default_rng(42), side)
            self.assertEqual(x.shape, (112, 112, 3))
            self.assertGreater(y.sum(), 0)
            self.assertGreater(np.nonzero(y)[1].mean(), 32)

    def test_fit_and_mapping(self):
        a, b = [fit([self.item], 42, steps=2) for _ in range(2)]
        for k, t in a.state_dict().items():
            self.assertTrue(torch.equal(t, b.state_dict()[k]))
        values = complete(a, self.item[0], np.array([41, 56]), np.array([1.0, 0.0]))
        self.assertEqual(values.shape, (176, 176))
        self.assertTrue(np.isfinite(values).all())

    def test_direction_preference_is_antisymmetric(self):
        z = self.item[0]
        c = np.array([44, 56])
        axis = np.array([1.0, 0.0])
        net = torch.nn.Linear(256, 1)
        self.assertAlmostEqual(sign(net, z, c, axis), -sign(net, z, c, -axis), places=6)

    def test_degenerate_cases_keep_the_initial_prediction(self):
        model = ZoneBreak()
        blank = np.zeros((112, 112), bool)
        self.assertIs(model.refine(None, blank), blank)
        with patch("normal_parts.zone_break.samples", return_value=[]):
            self.assertIsNone(ZoneBreak.learn(None, None, 42))

    def test_refinement_preserves_event_and_ablation(self):
        model = object.__new__(SharedInventory)
        mask = np.zeros((10, 10), bool)
        self.assertFalse(model.break_result(None, mask, "zone_fragment")[0].any())
        model.zone_break = Mock()
        model.zone_break.refine.return_value = ~mask
        for event in ("zone_fragment", "zone_contrast"):
            score, events = model.break_result(None, mask, event)
            self.assertEqual(events, [event])
            self.assertTrue((score > 0).all())
