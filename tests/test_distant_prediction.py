import unittest

import numpy as np
import torch

from normal_parts.distant_prediction import (
    Reliability,
    calibrate,
    evidence,
    partitions,
    predict_blocks,
)
from normal_parts.distant_prediction_check import run
from normal_parts.distant_prediction_results import METHODS, audit


class DistantTest(unittest.TestCase):
    def test_partition_covers_every_cell_exactly_once(self):
        blocks = list(partitions())
        self.assertEqual(len(blocks), 16)
        np.testing.assert_array_equal(sum(m.astype(int) for m, _ in blocks), 1)
        for hidden, visible in blocks:
            y, x = np.where(hidden)
            a, b = np.where(visible)
            dist = np.maximum(abs(y[:, None] - a), abs(x[:, None] - b))
            self.assertGreater(dist.min(), 1)

    def test_no_hidden_or_neighbouring_feature_leaks(self):
        rng = np.random.default_rng(42)
        train = rng.normal(size=(24, 16, 16, 2)).astype("f")
        x = train[:3].copy()
        hidden, visible = next(partitions())
        original = predict_blocks(train, x)
        x[:, ~visible] = 1000
        np.testing.assert_array_equal(
            original[:, hidden], predict_blocks(train, x)[:, hidden]
        )

    def test_link_breaking_preserves_observations(self):
        rng = np.random.default_rng(42)
        x = np.broadcast_to(
            rng.normal(size=(105, 1, 1, 1)) * 10, (105, 16, 16, 1)
        ).copy()
        a = evidence(x[:100], x[100:])
        b = evidence(x[:100], x[100:], shuffle=11)
        torch.testing.assert_close(a[..., 0], b[..., 0])
        self.assertLess(
            (a[..., 0] - a[..., 1]).square().mean(),
            (b[..., 0] - b[..., 1]).square().mean(),
        )

    def test_no_observed_value_in_reliability_inputs(self):
        x = torch.randn(50, 3)
        net = Reliability.fit([x], 42, steps=4)
        y = x.clone()
        y[:, 0] += 10
        torch.testing.assert_close(net(x), net(y))
        torch.testing.assert_close(net(x), Reliability.fit([x], 42, steps=4)(x))

    def test_each_validation_image_excluded_from_its_scale(self):
        v = torch.tensor([1.0, 3.0]).view(2, 1, 1, 1)
        peaks, fields = calibrate(v, v)
        np.testing.assert_allclose(peaks, [1 / 9, 9])
        np.testing.assert_allclose(fields.ravel(), [0.2, 1.8])
        with self.assertRaises(ValueError):
            calibrate(v[:1], v)

    def test_reject_alarm_below_limit(self):
        old = {"validation": [1, 2], "images": {"good/a": [0, {}]}}
        rec = {
            "validation": {m: [1, 2] for m in METHODS},
            "images": {"good/a": [0, {m: [1, 0, 0, 0, 0, 10] for m in METHODS}]},
        }
        audit(rec, old)
        rec["images"]["good/a"][1]["linear"][3] = 2
        with self.assertRaises(ValueError):
            audit(rec, old)
        with self.assertRaises(ValueError):
            run([])

    def test_exchange_model_detects_broken_correlations(self):
        from normal_parts.distant_prediction import Compatibility, association

        rng = torch.Generator().manual_seed(7)
        x = torch.randn(60, 4, 4, 2, generator=rng)
        data = torch.stack([x, x, torch.zeros_like(x)], -1)
        net = Compatibility.fit([data[:40]], 42, steps=80)
        corr = association(data[:40])
        torch.testing.assert_close(corr, torch.ones_like(corr))
        original = data[40:]
        swapped = original.clone()
        swapped[..., 0] = original[..., 0].roll(1, 0)
        self.assertGreater(
            net.score(swapped, corr).mean(), net.score(original, corr).mean()
        )
