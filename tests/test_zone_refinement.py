import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_refinement import ZoneMark, ZoneRefinement, sample, stain, train


class RefinementTest(unittest.TestCase):
    def setUp(self):
        self.model = ZoneRefinement()
        self.model.regions = [(0, 0, 112), (112, 0, 112)]
        self.model.color = np.array([45, 145, 200])
        self.model.radius = 30
        self.model.minimum = 400
        self.image = np.zeros((112, 224, 3), "uint8")
        self.image[20:40, 160:180] = self.model.color
        self.mask = np.zeros((112, 224), bool)
        self.mask[60:70, 160:180] = True
        self.model.net = Mock(return_value=torch.ones((1, 56, 56)))

    def test_partial_mark_keeps_mask(self):
        self.mask[20, 160] = True
        self.assertIs(self.model.refine(self.image, self.mask), self.mask)
        self.assertIsNone(self.model.net.call_args)

    def test_fourth_channel_and_projection(self):
        self.mask[10, 12] = True
        result = self.model.refine(self.image, self.mask)
        self.assertTrue(result[:, 112:].all())
        np.testing.assert_array_equal(result[:, :112], self.mask[:, :112])
        tile = self.model.net.call_args.args[0].numpy()[0]
        np.testing.assert_array_equal(tile[:, :, :3], self.image[:, 112:])
        np.testing.assert_array_equal(tile[:, :, 3], self.mask[:, 112:] * 255)
        self.assertEqual(self.mask.sum(), 201)

    def test_rejects_empty_or_unrelated_proposal(self):
        blank = np.zeros_like(self.mask)
        self.assertIs(self.model.refine(self.image, blank), blank)
        self.model.net.assert_not_called()
        score = torch.zeros((1, 56, 56))
        score[0, :10, :10] = 2
        self.model.net.return_value = score
        self.assertIs(self.model.refine(self.image, self.mask), self.mask)

    def test_no_visible_components(self):
        self.assertIsNone(
            ZoneRefinement.learn(
                np.zeros((12, 112, 112, 3), "uint8"), [(0, 0, 112, 112)], 42
            )
        )

    def test_training_is_repeatable(self):
        im = self.image[:, 112:].copy()
        mask = im.max(2) > 0
        row = (im, np.zeros_like(im), mask, np.array([57.5, 29.5]))
        for mode in range(9):
            x, y = sample(row, np.random.default_rng(42), mode)
            self.assertEqual(x.shape, (112, 112, 4))
            self.assertTrue(np.isin(x[:, :, 3], [0, 255]).all())
            self.assertEqual(y.shape, (112, 112))
        a = train([row], 42, steps=2)
        b = train([row], 42, steps=2)
        for key, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[key]))
        np.testing.assert_array_equal(im, self.image[:, 112:])

    def test_inventory_and_fragment_decisions_take_priority(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        model.support.predict.return_value = (self.mask, 1, 1)
        model.zone_refinement = Mock()
        model.predict(self.image)
        model.zone_refinement.refine.assert_not_called()
        model.support.predict.return_value = (self.mask, 0, 0)
        model.zone_surface = Mock()
        model.zone_surface.predict.return_value = self.mask
        model.zone_refinement.refine.return_value = self.mask
        _, events = model.predict(self.image)
        self.assertEqual(events, ["zone_damage"])
        model.zone_refinement.refine.assert_called_once_with(self.image, self.mask)
        model.zone_surface.predict.return_value = None
        model.zone_context = Mock()
        model.zone_context.refine.return_value = self.mask
        _, events = model.predict(self.image)
        self.assertEqual(events, ["zone_detail"])
        self.assertEqual(model.zone_refinement.refine.call_count, 2)

    def test_synthetic_stain_is_confined_to_visible_material(self):
        im = self.image[:, 112:].copy()
        mask = im.max(2) > 0
        row = (im, np.zeros_like(im), mask, None)
        edited, target = stain(row, np.random.default_rng(42), 0)
        self.assertTrue(target.any())
        self.assertFalse(target[~mask].any())
        self.assertTrue((edited != im).any())
        _, empty = stain((im, im, mask, None), np.random.default_rng(42), 0)
        self.assertFalse(empty.any())

    def test_mark_needs_a_peak_above_normal(self):
        mark = ZoneMark()
        mark.limit = 3.0
        mark.regions = self.model.regions
        mark.scores = Mock(return_value=np.array([[[1.0]], [[3.0]]]))
        self.assertIsNone(mark.predict(self.image))
        mark.scores.return_value[1] = 4
        m = mark.predict(self.image)
        self.assertFalse(m[:, :112].any())
        self.assertTrue(m[:, 112:].all())

    def test_trimming_needs_confidence_inside_alert(self):
        mark = ZoneMark()
        mark.limit = 2.0
        score = torch.full((1, 112, 112), -3.0)
        score[0, 0, 0] = 10.0
        score[0, 63, 51] = 3.0
        mark.net = Mock(return_value=score)
        mask = self.mask[:, 112:]
        tile = self.image[:, 112:]
        self.assertIs(mark.trim(tile, mask), mask)
        score[0, 63, 51] = 4.0
        result = mark.trim(tile, mask)
        self.assertEqual(result.sum(), 1)
        self.assertTrue(result[63, 51])

    def test_new_mark_only_follows_silent_decision(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        model.zone_refinement = Mock()
        model.zone_refinement.mark.predict.return_value = self.mask
        model.support.predict.return_value = (self.mask, 0, 1)
        self.assertEqual(model.predict(self.image)[1], ["extra"])
        model.zone_refinement.mark.predict.assert_not_called()
        model.support.predict.return_value = (np.zeros_like(self.mask), 0, 0)
        score, events = model.predict(self.image)
        self.assertEqual(events, ["zone_mark"])
        np.testing.assert_array_equal(score > 0, self.mask)

    def test_controls_preserve_original_threshold_and_count_good_errors(self):
        from normal_parts.refinement_check import compare, summarize

        self.model.minimum = 500
        results = compare(self.model, self.image, self.mask)
        self.assertEqual(self.model.minimum, 500)
        self.assertEqual(results["original"].sum(), 200)
        self.assertGreater(results["unrestricted"].sum(), 200)
        self.assertEqual(results["refined"].sum(), 200)
        metrics = summarize([(2, 2, 2, 0), (0, 4, 0, 1)])
        self.assertEqual(metrics["dice"], 0.5)
        self.assertEqual(metrics["macro_anomaly_dice"], 1)
