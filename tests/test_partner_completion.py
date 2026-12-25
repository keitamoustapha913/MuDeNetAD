import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.geometry_check import assign, compare
from normal_parts.partner_completion import MaskedGeometry, recover, tip


class GeometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        z = rng.uniform(-1, 1, 160)
        self.rows = np.stack(
            [
                np.column_stack([5 + z, z * 2]),
                np.column_stack([20 - 3 * z, z * 4]),
                np.column_stack([40 + z, z]),
            ],
            1,
        )

    def test_masked_transfer_has_no_target_input_or_rng_side_effect(self):
        state = torch.random.get_rng_state()
        model = MaskedGeometry.learn(self.rows[:120], self.rows[120:], 42)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(model.selected.any())
        for i in range(3):
            x = self.rows[-1].copy()
            before = model.complete(x, i)
            x[i] = np.nan
            np.testing.assert_array_equal(model.complete(x, i), before)
            np.testing.assert_allclose(before, self.rows[-1, i], atol=0.4)

    def test_reject_constant_nonfinite_or_small_sets(self):
        constant = np.ones((50, 2, 3))
        self.assertIsNone(MaskedGeometry.learn(constant, constant, 42))
        constant[0] = np.inf
        self.assertIsNone(MaskedGeometry.learn(constant, constant, 42))
        self.assertIsNone(MaskedGeometry.learn(self.rows[:10], self.rows[10:], 7))

    def test_independent_assignment_excludes_duplicate_roles(self):
        centers = np.array([[0, 0], [20, 5]])
        points = np.array([[[1, 0], [2, 0]], [[20, 6], [1, 1]]])
        np.testing.assert_array_equal(assign(points, centers), [[[1, 1], [20, 6]]])

    def test_transfer_beats_mean_and_scrambled_positions(self):
        result = compare(self.rows[:100], self.rows[100:130], self.rows[130:], 7)
        self.assertEqual(result["evaluated"], 30)
        self.assertLess(result["masked_rmse"], result["mean_rmse"])
        self.assertLess(result["masked_rmse"], result["shuffled_rmse"])


class PartnerTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((90, 160), bool)
        self.mask[39:42, 30:130] = True
        self.image = np.repeat(np.uint8(self.mask[:, :, None]) * 255, 3, axis=2)
        self.box = np.array([20.0, 40.0, 20.0, 40.0, 0.0])
        self.surface = SimpleNamespace(
            boxes=Mock(return_value=self.box[None]), palette=np.arange(512), width=5
        )
        net = Mock(mean=np.array([[20.0, 20.0, 0.0], [20.0, 20.0, 0.0]]))
        net.complete.return_value = [20.0, 40.0, 10.0]
        self.layout = SimpleNamespace(
            completion=net,
            divider=80,
            path=SimpleNamespace(window=np.array([[0.25, 0], [0.5, 0]])),
        )

    def test_projects_predicted_offset_at_tip_and_leaves_existing_part_clear(self):
        result = recover(self.layout, self.surface, self.image)
        self.assertTrue(result[12, 124])
        self.assertFalse(result[54, 124] or result[:, 20].any())
        self.assertFalse(
            recover(self.layout, self.surface, self.image, conditional=False)[12, 124]
        )

    def test_mirrored_visible_end_and_detached_span(self):
        b = self.box.copy()
        b[0] = 139
        self.surface.boxes.return_value = b[None]
        self.assertTrue(recover(self.layout, self.surface, self.image)[12, 35])
        self.mask[:, :60] = False
        self.assertIsNone(tip(self.box, 0, self.mask, 5))
        self.assertIsNone(tip(self.box, 0, np.zeros_like(self.mask), 5))

    def test_unreliable_evidence_abstains(self):
        self.image[:, 60:] = 0
        self.assertIsNone(recover(self.layout, self.surface, self.image))
        self.surface.boxes.return_value = np.stack([self.box, self.box])
        self.assertIsNone(recover(self.layout, self.surface, self.image))
        self.assertIsNone(recover(None, self.surface, self.image))
