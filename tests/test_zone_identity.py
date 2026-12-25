import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.zone_identity import ZoneIdentity, fit, pair


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((112, 112, 3), "uint8")
        self.mask = np.zeros((112, 112), bool)
        self.mask[30:50, 20:40] = True
        self.image[self.mask] = 220
        self.body = [
            (self.image, np.zeros_like(self.image), self.mask, np.array([30, 40]))
        ]
        self.model = ZoneIdentity()
        self.model.typical = 400
        self.model.background = np.zeros_like(self.image)
        self.model.threshold = 20
        self.model.response = Mock(return_value=self.mask.astype("f"))
        self.alert = self.mask.copy()
        self.alert[30:50, 45:65] = True
        self.alert[39, 39:46] = True

    def test_insertions_and_complete_copies_have_distinct_targets(self):
        rng = np.random.default_rng(42)
        before = self.image.copy()
        for foreign in [False, True]:
            x, y = pair(self.body, rng, foreign)
            self.assertEqual(y.any(), foreign)
            self.assertFalse(np.array_equal(before, x))
            np.testing.assert_array_equal(before, self.image)

    def test_repeatable_training(self):
        a = fit(self.body, 7, 2)
        b = fit(self.body, 7, 2)
        for k, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[k]))

    def test_selects_only_supported_component_across_bridge(self):
        mask, selected = self.model.refine(self.image, self.alert, True)
        self.assertTrue(selected)
        self.assertGreater((mask & self.mask).sum(), 350)
        self.assertFalse(mask[:, 45:].any())

    def test_multiple_zones_never_collapse_to_one(self):
        mask, selected = self.model.refine(self.image, self.alert, False)
        self.assertFalse(selected)
        self.model.response.assert_not_called()
        np.testing.assert_array_equal(mask, self.alert)

    def test_ambiguous_evidence_preserves_both_and_recovers_near_edge(self):
        self.model.response.return_value = self.alert.astype("f")
        self.image[29, 34] = 60
        self.image[10, 34] = 60
        mask, selected = self.model.refine(self.image, self.alert, True)
        self.assertFalse(selected)
        self.assertTrue(mask[self.alert].all())
        self.assertTrue(mask[29, 34])
        self.assertFalse(mask[10, 34])

    def test_empty_training_regions_abstain(self):
        images = np.zeros((18, 112, 112, 3), "uint8")
        self.assertIsNone(ZoneIdentity.learn(images, [(0, 0, 112, 112)], 7))
