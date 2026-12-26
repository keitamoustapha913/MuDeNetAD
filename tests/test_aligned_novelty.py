import unittest

import numpy as np
import torch

from normal_parts.aligned_novelty import aligned_deviations, register
from normal_parts.landmark_denoise import LandmarkDenoise, coordinates, corrupt, fit


class TestAlignedNovelty(unittest.TestCase):
    def test_translation_keeps_query_coordinates(self):
        ref = np.random.default_rng(42).integers(0, 200, (24, 24, 3), dtype=np.uint8)
        query = np.roll(ref, (2, -1), (0, 1))
        np.testing.assert_array_equal(register(ref, query), query)
        query[9:12, 10:13] = 255
        patches = np.repeat(ref[None], 8, axis=0)
        error = aligned_deviations(patches, query)
        self.assertGreater(error[10, 11], 100)
        self.assertEqual(error[:5].max(), 0)

    def test_constant_tie_does_not_shift(self):
        ref = np.zeros((24, 24, 3), np.uint8)
        self.assertIs(register(ref, ref + 1), ref)

    def test_corruption_labels_match_visible_edits(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            x = torch.rand(64, 3, 24, 24)
            edited, target = corrupt(x, coordinates(24))
            self.assertTrue(target.any())
            self.assertTrue((target.sum((1, 2, 3)) == 0).any())
            torch.testing.assert_close(
                target, ((edited - x).abs().mean(1, keepdim=True) > 0.035).float()
            )

    def test_training_is_repeatable_and_keeps_rng(self):
        x = np.random.default_rng(1).integers(256, size=(12, 24, 24, 3), dtype=np.uint8)
        state = torch.get_rng_state()

        def score():
            return LandmarkDenoise.difference(fit(x, 7, steps=2), x[0])

        a = score()
        self.assertEqual(a.shape, (24, 24))
        self.assertTrue(np.all((a >= 0) & (a <= 1)))
        np.testing.assert_array_equal(a, score())
        torch.testing.assert_close(torch.get_rng_state(), state)

    def test_confirmation_does_not_replace_existing_warnings(self):
        from normal_parts.novelty_agreement import agreement

        prior = {"a": [4, 0, 0], "b": [4, 1, 1], "c": [4, 0, 0]}

        def records(hit, keys):
            return {
                "limits": {"0": 1.0},
                "images": {
                    k: [4, {"any_0.5": [hit, 3]} if k in keys else {}] for k in prior
                },
            }

        results = agreement(prior, records(2, "abc"), records(1, "ab"))
        self.assertEqual(results["aligned_0.5"], dict(prior, a=[4, 2, 3]))
        self.assertEqual(results["network_0.5"], dict(prior, a=[4, 1, 3]))

    def test_support_ignores_isolated_scores_and_border_lines(self):
        from normal_parts.novelty_support import supported

        field = np.zeros((24, 24), "f")
        field[0, :] = 2
        field[5, 5] = 2
        self.assertEqual(supported(field, 1), {})
        field[10:12, 10:12] = 2
        field[12, 11] = 0.8
        masks = supported(field, 1)
        self.assertEqual(masks[1.0].sum(), 4)
        self.assertEqual(masks[0.5].sum(), 5)
        self.assertTrue(masks[0.5][12, 11])
