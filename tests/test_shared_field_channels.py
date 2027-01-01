import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from normal_parts.shared_field_agreement import agreement, stability
from normal_parts.shared_field_channels import (
    Channels,
    Coupling,
    Review,
    combine,
    location_errors,
)
from normal_parts.shared_field_channels_report import audit


class ChannelTests(unittest.TestCase):
    def test_signed_residual_retains_direction(self):
        x = np.zeros((4, 5, 40), "f")
        x[0, 0, 9] = -10
        mu = np.zeros_like(x)
        var = np.full_like(x, 4)
        avg, peak, delta = location_errors(x, mu, var)
        np.testing.assert_array_equal(avg, ((x - mu) ** 2 / var).mean(-1))
        self.assertEqual(peak[0, 0], 25)
        self.assertEqual(avg[0, 0], 25 / 40)
        self.assertEqual(delta[0, 0, 9], -5)

    def test_mean_and_peak_cannot_distinguish_unequal_signs(self):
        x = np.ones((5, 40), "f")
        changed = x.copy()
        changed[:, :12] *= -1
        for a, b in zip(
            location_errors(x, 0, 1)[:2],
            location_errors(changed, 0, 1)[:2],
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)

    def test_neural_score_learns_cross_channel_relationship(self):
        rng = torch.Generator().manual_seed(7)
        data = torch.randn((1200, 1), generator=rng).expand(-1, 40)
        model = Coupling(data[:1000], 42)
        original = data[1000:]
        changed = original.clone()
        changed[:, :12] *= -1
        self.assertGreater((model.score(changed) > model.score(original)).mean(), 0.9)

    def test_preserve_existing_masks_and_fallback_order(self):
        masks = {
            k: np.eye(4, k=i, dtype=bool)
            for i, k in enumerate(["mean", "peak", "spatial", "unplaced"])
        }
        result = combine(masks)
        self.assertIs(result["all"], masks["mean"])
        masks["mean"][:] = False
        self.assertIs(combine(masks)["all"], masks["spatial"])
        masks["spatial"][:] = False
        self.assertIs(combine(masks)["all"], masks["unplaced"])
        masks["unplaced"][:] = False
        self.assertIs(combine(masks)["all"], masks["peak"])
        self.assertFalse(combine(masks)["paired"].any())

    def test_empty_and_separated_candidate_pixels(self):
        x = np.zeros((20, 30), "f")
        gate = Review(np.stack([x] * 4))
        self.assertFalse(gate.detect(x).any())
        x[5, 5] = 10
        x[12, 15] = 5
        truth = np.zeros_like(x, bool)
        truth[12, 15] = True
        self.assertFalse((gate.detect(x) & truth).any())
        np.testing.assert_array_equal(audit(gate, x, x.shape, truth), [1, 1, 2])

    @patch(
        "normal_parts.shared_field_channels.train", return_value=torch.nn.Linear(40, 1)
    )
    def test_training_uses_matching_coordinates(self, train):
        x = np.random.default_rng(42).standard_normal((4, 10, 12, 40)).astype("f")
        ref = SimpleNamespace(
            center=np.zeros(40, "f"),
            scale=np.ones(40, "f"),
            refs={"net7": (x[0], np.ones_like(x[0]))},
        )
        model = Channels(ref, x, 7)
        np.testing.assert_allclose(
            model.spatial.center.numpy(),
            (x - x[0])[:, ::2, ::2].mean((0, 1, 2)),
            atol=1e-6,
        )
        maps = model.maps(x[0])
        self.assertFalse(maps["mean"].any())
        self.assertTrue(
            all(v.shape == (10, 12) and np.isfinite(v).all() for v in maps.values())
        )
        self.assertEqual(train.call_count, 2)

    def test_photo_agreement_is_weaker_than_region_agreement(self):
        zeros = np.zeros((10, 20), bool)
        masks = {k: zeros.copy() for k in ("mean", "peak", "spatial", "unplaced")}
        masks["spatial"][4:8, 5:7] = True
        masks["unplaced"][4:8, 9:11] = True
        masks["peak"][4:8, 6:8] = True
        result = agreement(masks)
        self.assertEqual(result["both_warn"].sum(), 8)
        self.assertFalse(result["overlap"].any())
        self.assertFalse(result["union"].any())
        self.assertEqual(result["vote"].sum(), 4)
        masks["unplaced"][4:8, 6:10] = True
        result = agreement(masks)
        self.assertEqual(result["overlap"].sum(), 4)
        self.assertEqual(result["union"].sum(), 24)
        masks["mean"][0, 0] = True
        for mask in agreement(masks).values():
            np.testing.assert_array_equal(mask, masks["mean"])

    def test_stability_counts_alarms_on_good_photos_and_overlap_on_damage(self):
        def rows(overlap, alarm):
            return {
                "mean": [
                    ("structural_anomalies", 20, overlap, 6),
                    ("good", 0, 0, alarm),
                ]
            }

        lines = list(stability(rows(0, 7), rows(3, 8)))
        self.assertIn("stability mean structural_anomalies 0 0 1 0", lines)
        self.assertIn("stability mean good 1 0 0 0", lines)
        with self.assertRaises(ValueError):
            list(stability(rows(0, 0), {}))
