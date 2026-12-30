import unittest
from pathlib import Path

import numpy as np
import torch

from normal_parts import site_patch_ranges as ranges


class PatchRangesTests(unittest.TestCase):
    def setUp(self):
        self.w = ranges.bank(42)
        self.normal = np.full((2, 24, 24, 3), 80, np.uint8)
        self.normal[:, 10:13, 10:13, 0] = 150

    def test_seeded_projection_bank_preserves_axes_and_rng(self):
        state = torch.get_rng_state()
        torch.testing.assert_close(ranges.bank(42), self.w)
        torch.testing.assert_close(self.w[:12], torch.eye(12))
        torch.testing.assert_close(self.w.norm(dim=1), torch.ones(48))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_translation_reduces_local_but_not_global_evidence(self):
        reference = ranges.bounds(self.normal, self.w)
        same = ranges.extract(self.normal, self.w, reference)
        self.assertEqual(same.abs().max().item(), 0)
        shifted = np.roll(self.normal, 2, axis=1)
        extra = ranges.extract(shifted, self.w, reference)
        self.assertGreater(extra[:, :4].max().item(), 1)
        self.assertEqual(extra[:, 4:].max().item(), 0)

    def test_nested_ranges_and_global_novelty(self):
        different = self.normal.copy()
        different[:, 7:14, 8:15, 2] = 255
        reference = ranges.bounds(self.normal, self.w)
        features = ranges.extract(different, self.w, reference)
        self.assertGreater(features[:, 10].amax().item(), 1)
        self.assertTrue((features[:, :4] >= features[:, 4:8]).all())
        self.assertTrue((features[:, 4:8] >= features[:, 8:]).all())

    def test_only_connected_positive_scores_grow_from_seed(self):
        data = np.full((3, 24, 24), -2, dtype="f")
        data[0, 2:7, 2:7] = 1
        data[1] = data[0]
        data[2, 2:7, 2:7] = 5
        data[2, 7:14, 4] = 0.2
        data[2, 17:19, 17:19] = 0.2
        masks = ranges.regions(data, 1)
        self.assertFalse(masks[0].any())
        self.assertTrue(masks[1, 13, 4])
        self.assertFalse(masks[1, 17, 17])

    def test_fold_roots_must_be_distinct(self):
        with self.assertRaises(ValueError):
            ranges.run([Path(".")] * 5)

    def test_fill_only_empty_predictions(self):
        prior = np.array([[7, 10, 3], [0, 20, 0], [0, 0, 0]])
        extra = np.array([[[8, 10, 6]], [[21, 20, 15]], [[5, 0, 0]]])
        result = ranges.fill_empty(prior, extra)
        np.testing.assert_array_equal(result[:, 0], prior)
        np.testing.assert_array_equal(
            result[:, 1], [[7, 10, 3], [21, 20, 15], [5, 0, 0]]
        )
        with self.assertRaises(ValueError):
            ranges.fill_empty(prior[::-1], extra)

    def test_projection_floor_excludes_weak_changes(self):
        fields = torch.zeros((3, 12, 24, 24))
        fields[1, 10, 5:14, 5:14] = 2
        fields[2, 10, 5:14, 5:14] = 4
        logits = np.full((3, 24, 24), -1, dtype="f")
        result = ranges.bounded_union(fields, logits, 1)
        self.assertFalse(result[0].any())
        self.assertTrue(result[1, 8, 8])

    def test_edit_schedule_balances_photos_without_changing_masks(self):
        images = np.broadcast_to(np.arange(50)[:, None, None, None], (50, 24, 24, 3))
        clean, changed, masks = ranges.balanced_edits(images)
        original, _, original_masks = ranges.tr.training_edits(images.astype("f"))
        np.testing.assert_array_equal(original, clean)
        np.testing.assert_array_equal(masks, original_masks)
        for operation in range(3):
            # Recover each source identity from the unchanged background.
            sources = [
                image[~mask][0, 0]
                for image, mask in zip(changed[operation::3], masks[operation::3])
            ]
            self.assertEqual(sorted(sources), list(range(2, 50)))
        with self.assertRaises(ValueError):
            ranges.balanced_edits(images[:48])

    def test_visibility_uses_full_receptive_field_but_never_adds_labels(self):
        observations = torch.zeros(2, 12, 12, 12)
        observations[0, 7, 2, 2] = 1
        labels = torch.ones(2, 12, 12)
        labels[0, 2, 2] = 0
        inputs, target = ranges.visible_labels(observations, labels)
        self.assertIs(inputs, observations)
        self.assertEqual(target.sum(), 24)
        self.assertEqual(target[0, 4, 4], 1)
        self.assertEqual(target[0, 2, 2], 0)
        self.assertEqual(target[0, 5, 2], 0)
        self.assertEqual(target[1].sum(), 0)
        self.assertEqual(labels.sum(), 287)
