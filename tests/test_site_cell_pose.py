import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_cell_palette as palette
from normal_parts import site_cell_pose as pose


class PoseTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((4, 6, 3), "B")
        self.empty = np.zeros((4, 6), bool)
        self.tip = self.empty.copy()
        self.tip[0, 2:4] = True
        self.axis = Mock()
        self.axis.options.return_value = {"strip": self.empty, "axis": self.tip}
        self.model = (object(), self.axis, None, None, None, None, None)

    def test_inventory_survives_even_when_shape_fires(self):
        options = pose.proposals(self.model, self.image, None)
        self.assertIsNone(options[-1])
        self.assertIs(options[-5], self.tip)
        counts = palette.combine(
            np.array([[12, 12, 12]]),
            [options],
            [self.image[:, :, 0] == 0],
            policies=pose.POLICIES,
        )
        np.testing.assert_array_equal(counts[0, -1], [12, 12, 12])
        np.testing.assert_array_equal(counts[0, -5], [2, 24, 2])

    def test_empty_uses_decoder_without_fragment_model(self):
        options = pose.proposals(self.model, self.image, self.empty)
        self.assertIs(options[1], self.empty)
        self.assertIs(options[2], self.tip)
        self.assertIs(options[-1], self.tip)

    def test_completion_and_review_are_distinct(self):
        fragment = self.tip.copy()
        fragment[1, 3] = True
        check = Mock()
        check.predict.return_value = fragment
        check.review.return_value = self.tip
        model = (object(), self.axis, object(), check, None, None, None)
        options = pose.proposals(model, self.image, self.empty)
        self.assertIs(options[3], fragment)
        self.assertIs(options[4], self.tip)
        prior = ~self.tip
        options = pose.proposals(model, self.image, prior)
        self.assertIs(options[4], prior)
        self.assertIs(options[-1], self.tip)

    def test_no_shape_alarm_keeps_surface_change(self):
        self.axis.options.return_value["axis"] = self.empty
        options = pose.proposals(self.model, self.image, self.tip)
        self.assertIs(options[-1], self.tip)

    def test_insufficient_training_data_preserves_previous_masks(self):
        with (
            patch.object(pose.StableMass, "learn") as fit,
            patch.object(pose.AxisDamage, "learn", return_value=None),
        ):
            train = self.image[None]
            model = pose.learn(train, train, [np.s_[0:2, 0:2]], (2, 2), 7)
            np.testing.assert_array_equal(fit.call_args.args[1], [[3, 2]])
        self.assertIsNone(model)
        options = pose.proposals(model, self.image, self.tip)
        self.assertEqual(len(options), len(pose.POLICIES) - 1)
        self.assertTrue(all(x is self.tip for x in options))

    def test_no_qualifying_layout_repeats_baseline(self):
        counts = np.array([[10, 4, 2], [0, 3, 0]])
        out = palette.combine(counts, None, None, policies=pose.POLICIES)
        np.testing.assert_array_equal(
            out, np.repeat(counts[:, None], len(pose.POLICIES), 1)
        )

    def test_only_confirmed_foreign_shape_can_replace_inventory(self):
        mass, extra, residual = Mock(), Mock(), Mock()
        mass.predict.return_value = ~self.tip
        extra.predict.return_value = mass.predict.return_value.copy()
        model = (mass, self.axis, None, None, extra, residual, None)
        self.assertIsNone(pose.proposals(model, self.image, None)[-1])
        extra.predict.return_value = self.tip
        options = pose.proposals(model, self.image, None)
        self.assertIsNone(options[-4])
        self.assertIs(options[-3], self.tip)
        self.assertIs(options[-1], self.tip)
        residual.predict.assert_not_called()

    def test_unknown_material_reviews_local_shape_only(self):
        mass, extra, residual = Mock(), Mock(), Mock()
        residual.predict.return_value = ~self.tip
        model = (mass, self.axis, None, None, extra, residual, None)
        options = pose.proposals(model, self.image, self.empty)
        extra.predict.assert_not_called()
        residual.predict.assert_called_once_with(mass, self.image, self.tip)
        self.assertIs(options[-3], self.tip)
        self.assertIs(options[-1], residual.predict.return_value)

    def test_only_unchanged_surface_warning_gets_whole_shape(self):
        outline = Mock()
        outline.outline.return_value = ~self.tip
        model = (*self.model[:-1], outline)
        pose.proposals(model, self.image, self.tip)
        pose.proposals(model, self.image, ~self.tip, surface=True)
        pose.proposals(model, self.image, None, surface=True)
        outline.outline.assert_not_called()
        options = pose.proposals(model, self.image, self.tip, surface=True)
        self.assertIs(options[-1], outline.outline.return_value)
        outline.outline.assert_called_once_with(self.image, self.tip)
