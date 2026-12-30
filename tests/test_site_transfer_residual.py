import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts import site_transfer_residual as transfer
from normal_parts import site_transfer_residual_check as check


class ResidualTransferTest(unittest.TestCase):
    def test_synthetic_changes_are_confined_and_reproducible(self):
        grids = np.random.default_rng(42).uniform(50, 160, (6, 8, 8, 6)).astype("f")
        copy = grids.copy()
        changed, area = transfer.edits(grids, 7)
        np.testing.assert_array_equal(grids, copy)
        np.testing.assert_array_equal(changed[~area], grids[~area])
        np.testing.assert_array_equal(changed, transfer.edits(grids, 7)[0])
        self.assertTrue(np.all((changed != grids).any((1, 2, 3))))

    def test_reference_has_no_dependence_on_other_queries(self):
        grids = np.random.default_rng(12).uniform(15, 110, (100, 8, 8, 6)).astype("f")
        ref = transfer.Reference.learn(grids[:-2])
        x = ref.inputs(grids[-2:])
        torch.testing.assert_close(x[:1], ref.inputs(grids[-2:-1]), atol=1e-4, rtol=1e-4)
        self.assertTrue(torch.isfinite(x).all())

    def test_counts_equal_full_resolution_and_ties_share_budget(self):
        target = np.zeros((15, 21), bool)
        target[2:9, 3:19] = True
        size, truth = check.areas([None, target], target.shape, 4)
        scores = np.zeros((3, 4, 4), "f")
        scores[2, :2, 1:3] = 3
        rows, recall = check.measure(scores, 1, size, truth)
        expected = cv.resize(scores[2], (21, 15), interpolation=cv.INTER_NEAREST) > 0
        np.testing.assert_array_equal(rows[0], [0, 0, 0])
        np.testing.assert_array_equal(rows[1], [expected.sum(), target.sum(), (expected & target).sum()])
        self.assertAlmostEqual(recall[1], 0.5 * (expected & target).sum() / target.sum())

    def test_fit_does_not_change_caller_rng(self):
        state = torch.random.get_rng_state()
        x = torch.zeros(8, 12, 8, 8)
        model = transfer.fit([(x, torch.zeros(8, 8, 8))], 7, steps=2)
        self.assertEqual(transfer.score(model, x).shape, (8, 8, 8))
        torch.testing.assert_close(state, torch.random.get_rng_state())

    def test_scale_alarm_does_not_expand_into_disconnected_positive_regions(self):
        logits = np.full((2, 32, 32), -1, "f")
        logits[0, 3, 3] = 4
        logits[1, 4:8, 4:8] = 2
        logits[1, 25, 25] = 1
        peak, seeds, grown, single = transfer.outlines(logits, 1)[0]
        self.assertFalse(peak.any())
        self.assertFalse(single.any())
        self.assertTrue(seeds.any())
        self.assertTrue(grown[4:8, 4:8].all())
        self.assertFalse(grown[25, 25])

    def test_excludes_target_collection_from_classifier_training(self):
        from unittest.mock import patch
        from pathlib import Path

        train = torch.ones(8, 12, 4, 4)
        sources = {"source": (train, torch.zeros(8, 4, 4)), "target": (None, None)}
        dataset = None, [0], None, [Path("good/x.png")], [None], (16, 16)
        with patch.object(transfer, "fit", return_value=None) as fit, patch.object(
            transfer, "score", return_value=np.zeros((2, 32, 32), "f")
        ):
            features = torch.zeros((2, 12, 32, 32))
            rows, _, _, counts = check.compare(dataset, features, sources, "target", 42)
        self.assertEqual(len(fit.call_args_list), 2)
        self.assertTrue(all(len(call.args[0]) == 1 for call in fit.call_args_list))
        np.testing.assert_array_equal(rows[:, 2:], counts[:, [0, 4]])
