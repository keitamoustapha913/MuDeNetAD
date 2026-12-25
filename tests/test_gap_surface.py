import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.gap_surface import GapSurface, context, draw, raw, train
from normal_parts.shared_inventory import SharedInventory


class GapSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((96, 112), bool)
        self.model = GapSurface(self.mask, 100, 100, self.mask.copy(), limit=2)
        self.scores = np.zeros_like(self.mask, dtype="f")
        self.scores[40, 35] = 3
        self.visible = self.mask.copy()
        self.visible[:, 55:60] = False
        self.prob = np.zeros((*self.mask.shape, 3), "f")

    def test_compact_requires_supported_connected_pixels(self):
        self.prob[35:48, 26:44, 1] = 0.9
        self.prob[35:48, 70:90, 1] = 0.9
        mask = self.model.segment(self.scores, self.visible, self.prob)
        self.assertEqual(mask.sum(), 13 * 18)
        self.assertFalse(mask[:, 70:].any())

    def test_extended_requires_visibility_occupancy_and_edge(self):
        self.prob[:, :, 2] = 1
        self.model.occupied[:10] = False
        mask = self.model.segment(self.scores, self.visible, self.prob)
        np.testing.assert_array_equal(mask[:, 0], self.model.occupied[:, 0])
        self.assertFalse(mask[:, 55:].any())
        self.prob.fill(0)
        self.assertIsNone(self.model.segment(self.scores, self.visible, self.prob))

    def test_faint_or_absent_edges_abstain(self):
        self.prob[:, :, 2] = 1
        self.scores.fill(1)
        self.assertIsNone(self.model.segment(self.scores, self.visible, self.prob))
        self.assertIsNone(
            self.model.predict(np.full((*self.mask.shape, 3), 170, "uint8"))
        )

    def test_empty_neural_result_retains_only_connected_strong_evidence(self):
        image = np.zeros((*self.mask.shape, 3), "uint8")
        self.scores[40, 36:39] = 1.8
        self.scores[40, 73] = 1.9
        response = (self.scores, self.visible, self.scores, self.scores)
        with (
            patch.object(self.model, "field", return_value=response),
            patch("normal_parts.gap_surface.raw", return_value=self.prob),
        ):
            self.assertIsNone(self.model.predict(image, fallback=False))
            mask = self.model.predict(image)
            self.assertEqual(mask.sum(), 4)
            self.assertFalse(mask[40, 73])
            self.visible[40, 35] = False
            self.assertIsNone(self.model.predict(image))

    def test_draw_has_two_classes_and_masks_hidden_areas(self):
        g = np.full((64, 64), 170, "f")
        d = np.full_like(g, 12)
        d[:, :16] = 0
        src = context(g, d)
        codes = set()
        rng = np.random.default_rng(42)
        for _ in range(24):
            altered, target = draw(src, rng)
            codes.update(np.unique(target))
            self.assertFalse(target[:, :16].any())
            np.testing.assert_array_equal(altered[:, :16, 0], src[:, :16, 0])
        self.assertEqual(codes, {0, 1, 2})

    def test_three_class_logits(self):
        image = np.full((64, 64, 3), 100, "uint8")
        with torch.random.fork_rng(devices=[]):
            net = train([image], 7, steps=1)
        probs = raw(net, image)
        self.assertEqual(probs.shape, (32, 32, 3))
        np.testing.assert_allclose(probs.sum(2), 1, atol=1e-6)

    def test_constant_surface_cannot_calibrate(self):
        images = np.full((12, *self.mask.shape, 3), 160, "uint8")
        self.assertIsNone(GapSurface.learn(images, self.mask, 100, 42))

    def test_calibration_only_raises_threshold(self):
        example = np.full((*self.mask.shape, 3), 180, "uint8")
        with patch.object(
            self.model, "field", return_value=(self.scores, None, None, None)
        ):
            self.model.calibrate([example])
            self.scores.fill(0)
            self.model.calibrate([example])
        self.assertEqual(self.model.limit, 3)

    def test_gap_runs_only_after_earlier_checks_abstain(self):
        model = SharedInventory.__new__(SharedInventory)
        gap = Mock()
        model.gap_surfaces = (gap,)
        model.primary = Mock(return_value=(np.zeros((20, 20), "f"), []))
        model.edge_repair = Mock()
        model.edge_repair.predict.return_value = self.scores
        self.assertEqual(model.predict(None)[1], ["edge_repair"])
        gap.predict.assert_not_called()
        model.edge_repair = None
        gap.predict.return_value = self.scores
        self.assertEqual(model.predict(None)[1], ["gap_surface"])
        model.primary.return_value = (self.scores, ["prior"])
        self.assertEqual(model.predict(None)[1], ["prior"])
        gap.predict.assert_called_once()


class GapControlTests(unittest.TestCase):
    def test_insert_requires_exposed_space(self):
        from normal_parts.gap_surface_check import insert

        image = np.full((100, 100, 3), 150, "uint8")
        distance = np.zeros((100, 100), "f")
        rng = np.random.default_rng(42)
        self.assertIsNone(insert(image, distance, rng))
        distance[50, 50] = 20
        changed, mask = insert(image, distance, rng)
        self.assertTrue(mask[50, 50])
        self.assertTrue(np.any(image[mask] != changed[mask]))
        np.testing.assert_array_equal(changed[:10], image[:10])

    def test_audit_counts_abstention_as_miss(self):
        from normal_parts.gap_surface_check import audit

        image = np.full((100, 100, 3), 150, "uint8")
        model = Mock(limit=1.0)
        zeros = np.zeros(image.shape[:2], "f")
        distance = zeros.copy()
        distance[50, 50] = 20
        model.field.return_value = (zeros, zeros > 0, zeros, distance)
        model.predict.return_value = None
        result = audit(model, [image])
        self.assertEqual(result["insertions"], 1)
        self.assertEqual(result["clean_alerts"], 0)
        self.assertEqual(result["network"], {"mean_dice": 0, "overlap": 0})
