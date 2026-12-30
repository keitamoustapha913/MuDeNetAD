import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_patch_recovery as recovery


class RecoveryTests(unittest.TestCase):
    def test_reference_features_use_local_and_global_matches(self):
        bank = np.zeros((10, 1024, 6), dtype="f")
        bank[0, 0] = 1
        bank[1:, 1:] = 100
        x = recovery.ref_inputs(bank, np.zeros_like(bank[:1]))
        self.assertEqual(tuple(x.shape), (1, 24, 32, 32))
        self.assertEqual(x[0, :12].abs().sum(), 0)
        self.assertAlmostEqual(x[0, 12, 0, 0].item(), np.log1p(0.1))

    def test_calibration_excludes_self_and_edit_sources_as_queries(self):
        train = np.arange(107)

        def record(bank, query):
            self.assertFalse(np.intersect1d(bank, query).size)
            self.assertEqual(len(bank), 59)
            return torch.from_numpy(query)

        with patch.object(recovery, "ref_inputs", side_effect=record):
            result = recovery.calibration_inputs(train)
        np.testing.assert_array_equal(result.numpy(), train[:-48])

    def test_more_healthy_views_block_a_spurious_peak(self):
        logits = np.full((3, 32, 32), -1, dtype="f")
        logits[1:, 10, 10] = [3, 8]
        extra = np.full((4, 32, 32), -1, dtype="f")
        extra[0, 10, 10] = 5
        local = np.ones_like(logits)
        local[1:, 10, 10] = 100
        masks = recovery.proposals(logits, extra, local, 1)
        self.assertTrue(masks[0, 2].any())
        self.assertFalse(masks[0, 4].any())
        self.assertTrue(masks[1, 4, 10, 10])
        self.assertTrue(masks[0, 5].any())

    def test_existing_predictions_preserved_even_if_wrong(self):
        baseline = np.array([[3, 8, 0], [0, 8, 0], [0, 0, 0]])
        alt = np.array([[[8, 8, 8]], [[7, 8, 6]], [[1, 0, 0]]])
        result = recovery.combine(baseline, alt)
        np.testing.assert_array_equal(result[:, 0], baseline)
        np.testing.assert_array_equal(result[0, 1], baseline[0])
        np.testing.assert_array_equal(result[1:, 1], alt[1:, 0])

    def test_native_masks_and_count_based_replay_agree(self):
        from normal_parts import site_inventory_route as route

        rng = np.random.default_rng(42)
        masks = rng.random((3, 231, 342)) > 0.9
        masks[1:] = False
        truth = rng.random(masks.shape) > 0.8
        proposals = rng.random((3, 6, 32, 32)) > 0.95
        extra = route.members.gr.compare_masks(
            proposals.repeat(4, 2).repeat(4, 3), truth, truth.shape[1:]
        )
        replay = recovery.combine(route.score([masks], truth)[:, 0], extra)
        actual = [
            np.stack(
                [
                    recovery.apply(mask, p, policy)
                    for mask, p in zip(masks, proposals, strict=True)
                ]
            )
            for policy in recovery.POLICIES
        ]
        np.testing.assert_array_equal(route.score(actual, truth), replay)
