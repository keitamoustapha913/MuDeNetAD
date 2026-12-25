import unittest

import numpy as np
import torch

from normal_parts.cell_totals import (
    CellTotals,
    ChangeType,
    describe,
    footprint,
    interventions,
    objective,
    scramble,
    totals,
)
from normal_parts.cell_totals_results import measure


class CellTotalsTest(unittest.TestCase):
    def test_permutation_preserves_total_but_moves_evidence(self):
        x = np.random.default_rng(42).normal(size=(20, 4, 4, 3)).astype("f")
        model = CellTotals.fit(x, 42, steps=5)
        score, signed, delta = model.evaluate(x)
        moved = model.evaluate(x.transpose(0, 2, 1, 3))[0]
        np.testing.assert_allclose(score, moved, atol=1e-5)
        np.testing.assert_allclose(
            signed.sum((1, 2)), score**2 * delta.size(-1), atol=1e-4
        )

    def test_scrambled_control_keeps_sites(self):
        x = torch.arange(15 * 4 * 2).reshape(15, 4, 2)
        y = scramble(x)
        torch.testing.assert_close(x, y.sort(0).values)
        torch.testing.assert_close(y[..., 1] - y[..., 0], torch.ones_like(y[..., 0]))

    def test_objective_rewards_constant_totals(self):
        x = torch.tensor([[-1.0, 1.0], [1.0, -1.0]])[:, :, None]
        self.assertLess(objective(x), objective(x[:, 0:1].repeat(1, 2, 1)))

    def test_interventions_and_scoring(self):
        x = np.random.default_rng(4).integers(
            256, size=(6, 128, 128, 3), dtype=np.uint8
        )
        train = np.stack([describe(i) for i in x])
        samples = interventions(train, 7)
        np.testing.assert_array_equal(samples[: len(x)], train)
        self.assertEqual(len(samples), 7 * len(x))
        model = CellTotals.fit(train, 7, steps=2)
        features = totals(model, samples)
        classifier = ChangeType.fit(features, 7, steps=3)
        score, missing = classifier.classify(features)
        self.assertEqual(len(missing), len(samples))
        self.assertTrue(np.isfinite(score).all())

    def test_activity_footprint_follows_movement(self):
        delta = torch.zeros(5, 32, 32, 2)
        delta[:, 5:13, 20:30] = 2
        mask = footprint(delta.flatten(1, 2), (64, 64))
        self.assertTrue(mask[16, 48])
        self.assertFalse(mask[44, 20])

    def test_selection_changes_mask_only(self):
        record = {"normal": [1], "images": {}}
        for group, t in (
            ("good", 0),
            ("structural_anomalies", 10),
            ("logical_anomalies", 10),
        ):
            for i in (0, 1):
                record["images"][f"{group}/{i}"] = [
                    t,
                    {"region": [2, t, 10, bool(i)], "learned": [2, 0, 2]},
                ]
        self.assertEqual(measure(record, "adaptive")["proposal"], 50)
        self.assertEqual(measure(record, "local")["proposal"], 0)
        self.assertEqual(measure(record, "region")["proposal"], 100)

    def test_strided_input_matches_contiguous(self):
        image = np.random.default_rng(42).integers(
            256, size=(191, 386, 3), dtype=np.uint8
        )[:, 1::2]
        np.testing.assert_array_equal(describe(image), describe(image.copy()))

    def test_same_seed_repeats_fit(self):
        train = np.random.default_rng(1).normal(size=(30, 5, 5, 3)).astype("f")
        a = CellTotals.fit(train, 13, steps=6)
        b = CellTotals.fit(train, 13, steps=6)
        for k in (0, 1):
            np.testing.assert_array_equal(a.evaluate(train)[k], b.evaluate(train)[k])
