import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.site_chroma_field import (
    ChromaField,
    fields,
    segment,
    stable,
    strongest_component,
)
from normal_parts.site_chroma_field_probe import transfers, trial
from normal_parts.site_inventory import Inventory


class ChromaFieldTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((128, 160, 3), 80, np.uint8)
        self.image[12:116, 42:132, 2] = 160
        self.train = np.stack([self.image, self.image + 10, self.image - 10])
        self.val = self.train[:1]

    def test_optional_inventory_review_does_not_depend_on_product_route(self):
        with patch.object(Inventory, "_discover", return_value=Inventory(object())):
            model = Inventory.learn(self.train, self.val, 42, chroma_field="direct")
        prior = np.zeros(self.image.shape[:2], bool)
        change = self.image.copy()
        change[50:80, 72:100, 1] = 180
        with patch.object(Inventory, "_predict", return_value=prior):
            self.assertTrue(model.predict(change)[64, 86])
            prior[0, 0] = True
            self.assertIs(model.predict(change), prior)
        with patch.object(Inventory, "_discover", return_value=None):
            self.assertIsNone(
                Inventory.learn(self.train, self.val, 42, chroma_field="direct")
            )

    def test_neural_alarm_uses_connected_evidence_inside_stable_area(self):
        logits = np.full((10, 12), -1.0, dtype="f")
        logits[1:4, 1:4] = 1
        logits[8, 8] = 8
        logits[0, 11] = 20
        core = np.ones_like(logits, bool)
        core[0, 11] = False
        score, region = strongest_component(logits, core)
        self.assertEqual(score, 9)
        self.assertEqual(region.sum(), 9)
        score, region = strongest_component(logits, core & False)
        self.assertEqual(score, 0)
        self.assertFalse(region.any())

    def test_neural_calibration_keeps_ties_and_checks_both_splits(self):
        model = ChromaField.learn(self.train, self.val, 42, learned=False)
        with self.assertRaises(ValueError):
            model.calibrate_neural(self.train, self.val)
        model.net = torch.nn.Identity()
        logits = np.ones(model.core.shape, "f")
        with patch(
            "normal_parts.site_chroma_field.neural_field",
            side_effect=[logits] * 3 + [logits * 2, logits * 2, logits * 3],
        ):
            model.calibrate_neural(self.train, self.val)
            blank = np.zeros(self.image.shape[:2], bool)
            self.assertFalse(model.predict(self.image, blank).any())
            self.assertTrue(model.predict(self.image, blank).any())

    def test_copy_controls_share_the_target_and_preserve_the_source(self):
        core = np.zeros((32, 40), bool)
        core[15, 20] = True
        donor = np.broadcast_to(
            np.arange(160, dtype=np.uint8)[None, :, None], self.image.shape
        ).copy()
        original = self.image.copy()
        same, other, mask = transfers(
            self.image, donor, core, np.random.default_rng(42)
        )
        self.assertEqual(mask.sum(), 48 * 48)
        np.testing.assert_array_equal(same[mask], donor[mask])
        np.testing.assert_array_equal(same[~mask], original[~mask])
        np.testing.assert_array_equal(other[~mask], original[~mask])
        np.testing.assert_array_equal(self.image, original)
        self.assertFalse(np.array_equal(same, other))
        with self.assertRaises(ValueError):
            trial([], [self.image])

    def test_equal_channel_offsets_cancel_at_every_scale(self):
        np.testing.assert_array_equal(fields(self.image), fields(self.image + 40))

    def test_gray_reference_has_no_eligible_region(self):
        values = np.zeros((32, 40, 9), np.float32)
        self.assertFalse(stable(values, values + 1).any())
        self.assertIsNone(ChromaField.learn(self.train * 0, self.val, 42))
        self.assertIsNone(ChromaField.learn([], self.val, 42))

    def test_observed_region_and_healthy_calibration(self):
        model = ChromaField.learn(self.train, self.val, 42, learned=False)
        self.assertTrue(model.core[16, 21])
        self.assertFalse(model.core[16, 2])
        blank = np.zeros(self.image.shape[:2], bool)
        self.assertFalse(model.predict(self.image, blank).any())
        change = self.image.copy()
        change[50:80, 72:100, 1] = 180
        mask = model.predict(change, blank)
        self.assertTrue(mask[64, 86])
        self.assertFalse(blank.any())
        self.assertIs(model.predict(change, mask), mask)

    def test_outline_keeps_only_the_confirmed_component(self):
        response = np.zeros((12, 14), np.float32)
        response[4, 5] = 4
        response[1, 1] = 10
        core = np.zeros_like(response, bool)
        core[3:9, 3:9] = True
        logits = np.full_like(response, -1)
        logits[3:6, 4:7] = 1
        logits[10:, 10:] = 1
        self.assertEqual(segment(response, core, 3, logits).sum(), 9)
        self.assertFalse(segment(response, core, 4, logits).any())
        logits[4, 5] = -1
        self.assertFalse(segment(response, core, 3, logits).any())

    def test_boundary_training_repeats_and_preserves_rng(self):
        state = torch.get_rng_state()
        first = ChromaField.learn(self.train, self.val, 42)
        second = ChromaField.learn(self.train, self.val, 42)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        for a, b in zip(first.net.parameters(), second.net.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
