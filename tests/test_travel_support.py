import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from travel_audit import compare, replay
from travel_review import TravelReview
from travel_support import density, ranks, samples, score


class TravelTest(unittest.TestCase):
    def test_foreground_ranks_ignore_empty_borders_and_gaps(self):
        mask = np.zeros((7, 8), bool)
        mask[2:6, 2:7] = True
        mask[3, 3] = False
        xy = ranks(mask)
        self.assertTrue(np.isfinite(xy).all())
        np.testing.assert_allclose(xy[3, 4], [1.5 / 4, 1.5 / 4])
        np.testing.assert_allclose(xy[mask], ranks(np.pad(mask, 3))[np.pad(mask, 3)])

    def test_density_repeats_and_prefers_observed_area(self):
        rng = np.random.default_rng(1)
        ref = rng.random((8, 128, 2), dtype="f")
        pos = ref * 0.2
        a, b = [density(pos, ref, 7, steps=80) for _ in range(2)]
        for p, q in zip(a.parameters(), b.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))
        self.assertGreater(score(a, pos).mean(), score(a, ref).mean())

    def test_empty_training_views_declined(self):
        blank = np.zeros((30, 30), "B")
        with self.assertRaises(ValueError):
            samples([(blank, blank)] * 14, 42)

    def test_only_broad_predictions_change(self):
        image = np.zeros((10, 20, 3), "B")
        model = TravelReview(Mock(), None, 0.1)
        prior = np.zeros((10, 20), bool)
        prior[0] = True
        self.assertIs(model.predict(image, prior), prior)
        model.support.maps.assert_not_called()
        model.support.maps.return_value = {"0.001": np.ones_like(prior)}
        with patch.object(model, "occupied", return_value=prior):
            np.testing.assert_array_equal(
                model.predict(image, np.ones_like(prior)), ~prior
            )

    def test_replay_can_extend_and_shrink(self):
        lines = [
            "a good/1 0 0 0 0 0",
            "a logical_anomalies/2 4 2 3 2 3",
            "a structural_anomalies/3 5 4 4 4 4",
        ]
        rows = {
            "logical_anomalies/2": {
                m: [4, 4, 4] for m in ["exterior", "0", "0.001", "0.01", "0.05"]
            }
        }
        products = {"a": {"42": [0.1, {}, rows]}}
        results = replay(products, 42, lines)
        self.assertEqual(results["0"][0], [0, 0, 1])
        with self.assertRaises(ValueError):
            replay(products, 42, lines + lines)
        with self.assertRaises(ValueError):
            compare({"a": None}, products, 42)
