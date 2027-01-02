import unittest
from unittest.mock import Mock

import numpy as np
import torch

from normal_parts.shared_surface_presence import (
    Coverage,
    Inspector,
    Presence,
    fit,
    hue,
    shortage,
)


class PresenceTests(unittest.TestCase):
    def test_share_drop_requires_material_in_healthy_reference(self):
        floor = torch.tensor([0.0, 0.2, 0.3])
        self.assertFalse(shortage(torch.tensor([0.0, 0.1, 0.3]), floor))
        self.assertTrue(shortage(torch.tensor([0.0, 0.08, 0.3]), floor))

    def test_training_is_repeatable_and_keeps_rng(self):
        x = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]] * 8)
        state = torch.get_rng_state()
        shares = [fit(x, 7, 4)(x) for _ in range(2)]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        torch.testing.assert_close(shares[0], shares[1])
        torch.testing.assert_close(shares[0].sum(-1), torch.ones(8))

    def test_average_hue_across_wraparound(self):
        a = np.deg2rad(np.array([[359, 1, 359]] * 3, dtype="f"))
        mean = hue(np.dstack([np.cos(a), np.sin(a)]), 3)
        self.assertGreater(mean[1, 1, 0], 0.99)

    def test_coverage_only_marks_gaps_beyond_healthy_variation(self):
        zone = np.ones((4, 4), bool)
        zone[0] = False
        fields = np.ones((3, 4, 4), bool)
        fields[0, 1, 1] = False
        fields[:, :, 0] = False
        model = Coverage.learn(fields, zone)
        for im in fields:
            self.assertFalse(model.missing(im).any())
        observed = fields[0].copy()
        observed[2] = False
        self.assertEqual(model.missing(observed).sum(), 4)
        self.assertIsNone(Coverage.learn(~fields, np.zeros_like(zone)))

    def test_combo_uses_local_average_and_gap_only(self):
        shape = (128, 160)
        mask = np.zeros(shape, bool)
        mask[0, 0] = True
        gap = np.zeros(shape, bool)
        gap[-1, -1] = True
        model = Presence(
            [(5, mask, lambda x: torch.zeros(1), torch.ones(1))],
            lambda x: ~gap,
            Coverage(gap, 1.0),
            None,
        )
        prior = np.zeros(shape, bool)
        result = model.options(np.zeros((*shape, 3), "B"), prior)
        self.assertFalse(result["pixel"].any())
        self.assertEqual(result["joint"].sum(), 2)
        self.assertFalse(prior.any())
        self.assertIs(model.options(None, gap)["joint"], gap)

    def test_ineligible_returns_base(self):
        base = Mock()
        self.assertIs(Inspector(base, None).predict(None), base.predict.return_value)

    def test_transition_band_has_no_label(self):
        from normal_parts.shared_surface_presence import confident_labels

        region = np.array([[False, False, True, True]])
        zone = np.array([[False, True, True, True]])
        known, labels = confident_labels(region, zone)
        np.testing.assert_array_equal(known, [True, False, True, True])
        np.testing.assert_array_equal(labels, [False, True, True])
