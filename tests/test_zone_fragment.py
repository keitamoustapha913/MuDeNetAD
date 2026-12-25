"""Checks on fragment synthesis, pose search, calibration and routing."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.fragment_check import probe
from normal_parts.shared_inventory import SharedInventory
from normal_parts.zone_fragment import (
    ZoneFragment,
    fit,
    reconstruct,
    samples,
    score,
    truncate,
)


class FragmentTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((112, 112, 2), "f")
        self.mask[50:63, 27:68, 0] = 1
        self.mask[46:67, 27:31, 0] = 1
        self.mask[55:58, 68:100, 1] = 1
        self.image = np.uint8(
            self.mask[:, :, :1] * [25, 80, 228] + self.mask[:, :, 1:] * [24, 55, 80]
        )
        self.model = SimpleNamespace(
            regions=[(0, 0, 112)],
            background=np.zeros_like(self.image)[None],
            channels=(2, 0, 203),
            mass=self.mask.sum(),
            template=self.mask,
        )

    def test_synthetic_end_edits_are_reproducible(self):
        item = samples(self.model, [self.image])[0]
        before = item[0].copy()
        for side in (-1, 1):
            edited = truncate(item, np.random.default_rng(42), side)
            np.testing.assert_array_equal(
                edited, truncate(item, np.random.default_rng(42), side)
            )
            self.assertTrue(edited[:, :, 0].any())
            self.assertLess(edited.sum(), before.sum())
            self.assertTrue((edited <= before).all())
        np.testing.assert_array_equal(item[0], before)

    def test_too_few_examples_abstain(self):
        self.assertIsNone(
            ZoneFragment.learn(self.model, [self.image], [self.image], 42)
        )
        with self.assertRaises(ValueError):
            probe(self.model, None, [self.image * 0], 42)

    def test_reconstruction_follows_observation(self):
        observed = self.mask.copy()
        observed[:, 48:] = 0
        for rotation in range(4):
            part, gain = reconstruct(self.mask, np.rot90(observed, rotation), 3)
            mask = np.rot90(part[32:144, 32:144], -rotation) > 0.22
            self.assertGreater(gain, 0)
            self.assertTrue(mask[56, 78])
            self.assertFalse(mask[56, 30])

    def test_repeated_training_matches(self):
        def run():
            net = fit(self.model, [self.image] * 48, 42, steps=1)
            return score(net, self.mask)

        np.testing.assert_array_equal(run(), run())

    def test_low_confidence_and_empty_zone(self):
        model = ZoneFragment()
        model.contrast = self.model
        model.net = Mock()
        model.net.return_value = torch.tensor([[10.0, 0.0, 0.0]] * 12)
        model.limit = 0
        self.assertIsNone(model.predict(self.image * 0))
        model.net.assert_not_called()
        im = self.image.copy()
        im[:, 49:] = 0
        self.assertIsNone(model.predict(im))
        model.net.assert_called_once()
        with patch.object(model, "response", return_value=(0, self.mask)):
            self.assertIsNone(model.predict(im))

    def test_probe_counts_missed_edits_and_isolates_direction_prior(self):
        self.model.bank = [(self.mask, self.mask.sum(2))]
        net = Mock()
        net.return_value = torch.tensor([[10.0, 0.0, 0.0]] * 12)
        result = probe(self.model, net, [self.image], 42)
        self.assertEqual(result["components"], 1)
        self.assertEqual(result["intact_alarms"], 0)
        for end in ("long_end", "short_end"):
            row = result[end]
            self.assertEqual(row["alarm_rate"], 0)
            self.assertEqual(row["with_classification_mean_dice"], 0)
            self.assertEqual(row["unguided_mean_dice"], row["reconstruction_mean_dice"])

    def test_control_skips_network_and_retains_shape_search(self):
        im = self.image.copy()
        im[:, 49:] = 0
        model = ZoneFragment()
        model.contrast = self.model
        model.net = None
        with patch("normal_parts.zone_fragment.score") as score_mock:
            gain, mask = model.response(im)
            score_mock.assert_not_called()
        self.assertGreater(gain, 0)
        self.assertTrue(mask[56, 78])
        self.assertFalse(mask[56, 30])

    def test_existing_decisions_and_fallback(self):
        model = SharedInventory.__new__(SharedInventory)
        model.mobile = None
        model.support = Mock()
        model.zone_fragment = Mock()
        mask = self.image.any(2)
        model.zone_fragment.predict.return_value = mask
        for missing, extra in [(1, 0), (0, 1), (1, 1)]:
            model.support.predict.return_value = mask, missing, extra
            model.predict(self.image)
        model.zone_fragment.predict.assert_not_called()
        model.support.predict.return_value = mask, 0, 0
        self.assertEqual(model.predict(self.image)[1], ["zone_fragment"])
        model.zone_completion = Mock()
        model.zone_completion.predict.return_value = mask
        model.zone_contrast = Mock()
        self.assertEqual(model.predict(self.image)[1], ["zone_fragment"])
        model.zone_contrast.predict.assert_not_called()
        model.zone_fragment.predict.return_value = None
        model.support.observe.return_value = mask, np.array([0.5])
        model.zone_contrast.predict.return_value = mask
        self.assertEqual(model.predict(self.image)[1], ["zone_contrast"])
