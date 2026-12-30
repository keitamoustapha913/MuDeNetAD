import unittest

import numpy as np
import torch

from normal_parts import site_region_prediction as rp


class RegionPredictionTests(unittest.TestCase):
    def test_alignment_is_invariant_to_member_permutations(self):
        masks = np.zeros((5, 2, 32, 32), "f")
        masks[:, 0, 15, 5] = 1
        masks[:, 1, 15, 26] = 1
        masks[1::2] = masks[1::2, ::-1].copy()
        labels = rp.partition(masks)
        np.testing.assert_array_equal(labels, np.tile(np.arange(32) >= 16, 32))

    def test_no_access_to_hidden_cells_within_shared_pool(self):
        rng = np.random.default_rng(42)
        labels = (np.arange(1024) % 32 >= 13).astype(int)
        training = rng.normal(100, 20, (15, 1024, 6)).astype("f")
        queries = np.repeat(training[:1], 2, axis=0)
        queries[1, labels == 0] += 60
        state = torch.get_rng_state()
        _, pred = rp.territory_fit(training, queries, labels, 42, steps=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        np.testing.assert_allclose(
            pred[0, labels == 0], pred[1, labels == 0], atol=1e-5
        )
        self.assertGreater(
            np.abs(pred[0, labels == 1] - pred[1, labels == 1]).max(), 0.01
        )

    def test_validation_uses_other_photos_and_query_uses_all(self):
        z = np.zeros((4, 1024, 6), "f")
        z[:, 0, 0] = [3, 4, 0, 10]
        scaled = rp.scores(z, np.zeros_like(z), 3, True)
        self.assertAlmostEqual(float(scaled[0, 0, 0]), 3 / np.sqrt(8), places=5)
        self.assertAlmostEqual(float(scaled[3, 0, 0]), 10 / np.sqrt(25 / 3), places=5)
        with self.assertRaises(ValueError):
            rp.scores(z, z, 1, True)

    def test_quiet_maps_and_isolated_alarm(self):
        scores = np.zeros((4, 32, 32), "f")
        scores[3, 10, 9] = 4
        warnings = rp.alarms(scores, 2)
        self.assertFalse(warnings[0].any())
        self.assertTrue(warnings[1, 10, 9])

    def test_singular_features_and_zero_predictions_match_location_control(self):
        train = np.ones((5, 1024, 6), "f")
        z = np.zeros((4, 1024, 6), "f")
        z[3, 400, 0] = 100
        masks = rp.whiten(train, z, np.zeros_like(z), 2)
        np.testing.assert_array_equal(masks[:, ::2], masks[:, 1::2])
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[1, :, 12, 16].all())
