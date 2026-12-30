import unittest

import numpy as np
import torch

from normal_parts import site_patch_match as match


class PatchMatchTest(unittest.TestCase):
    def setUp(self):
        self.normal = np.zeros((70, 5, 6, 6), "f")
        self.normal[:, 1, 1] = 100

    def test_move_is_familiar_only_without_position(self):
        shifted = np.roll(self.normal[:1], 3, axis=2)
        scores = match.correspond(self.normal, shifted)
        self.assertEqual(scores.shape, (1, 14, 5, 6))
        self.assertEqual(scores[:, :6].count_nonzero(), 0)
        self.assertGreater(scores[:, 6:, 1, 4].sum(), 0)
        self.assertEqual(scores[:, :, 0].count_nonzero(), 0)

    def test_unseen_patch_cannot_match_other_queries_or_scale_examples(self):
        changed = self.normal[:1].copy()
        changed[0, 3, 3] = 50
        self.normal[-1] = changed[0]
        scores = match.correspond(self.normal, changed)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertGreater(scores[0, :6, 3, 3].min(), 0)
        pair = match.correspond(self.normal, np.repeat(changed, 2, axis=0))
        torch.testing.assert_close(pair[:1], scores)

    def test_all_constant_features_and_insufficient_examples(self):
        self.normal.fill(0)
        self.assertEqual(
            match.correspond(self.normal, self.normal[:1]).count_nonzero(), 0
        )
        with self.assertRaises(ValueError):
            match.correspond(self.normal[:64], self.normal[:1])

    def test_source_features_follow_the_exact_training_edits(self):
        train = np.random.default_rng(42).uniform(1, 100, (116, 5, 6, 6)).astype("f")
        source, target = match.prep(train, self.normal[:1], self.normal[:2])
        clean, edits, _ = match.tr.training_edits(train)
        self.assertEqual(target.shape[0], 3)
        expected = match.correspond(train[:-48], np.concatenate([clean, edits]))
        torch.testing.assert_close(source, expected)
