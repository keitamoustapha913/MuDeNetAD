import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import reciprocal_verify as verify
from normal_parts.site_pair_review import PairReview, covers_body, interior_light


class PairReviewTest(unittest.TestCase):
    def setUp(self):
        self.masks = np.zeros((2, 10, 10), bool)
        self.masks[:, 2:8, 2:8] = True
        self.alert = np.zeros((10, 20), bool)
        self.alert[:, :10] = self.masks[0]
        self.image = np.zeros((10, 20, 3), np.uint8)

    def test_interior_includes_holes_and_excludes_rim(self):
        image = np.full_like(self.image, 120)
        image[2] = 0
        self.assertEqual(interior_light(image, self.masks), 120)
        self.masks[1, 5, 5] = False
        image[5, 14] = 10
        self.assertEqual(interior_light(image, self.masks), 10)

    def test_require_majority_of_warning_and_of_body(self):
        self.assertTrue(covers_body(self.alert, self.masks))
        self.assertTrue(covers_body(self.alert[:, ::-1], self.masks))
        self.assertFalse(covers_body(self.alert | self.alert[:, ::-1], self.masks))
        self.assertFalse(covers_body(np.ones_like(self.alert), self.masks))
        partial = self.alert.copy()
        partial[:5] = False
        self.assertFalse(covers_body(partial, self.masks))

    def test_inactive_collection_skips_training(self):
        self.assertIsNone(PairReview.learn([self.image] * 10, [self.image], 42))

    def test_small_warning_never_asks_verifier(self):
        model = PairReview(0, 0, 0, 0, 1, 0.2, None, None, None)
        with patch.object(model, "assess") as assess:
            results = model.options(self.image, self.alert)
            assess.assert_not_called()
            self.assertTrue(all(m is self.alert for m in results))

    def test_review_respects_axis_and_independent_decisions(self):
        model = PairReview(1, 0, 0, 0, 1, 0.1, None, None, None)
        decision = {"linear": [False], "neural": [True]}
        with patch.object(model, "assess", return_value=(self.masks, decision)):
            first, second = model.options(self.image.swapaxes(0, 1), self.alert.T)
            np.testing.assert_array_equal(first, self.alert.T)
            self.assertFalse(second.any())
            self.assertTrue(self.alert.any())

    def test_streaming_matches_batch_predictions(self):
        rng = np.random.default_rng(42)
        frames = rng.normal(size=(28, 2, 6))
        colors = rng.normal(size=(28, 3))
        frames[26, 1] = np.nan
        check = verify.fit(frames[:20], colors[:20], 9, 16, 42)
        batch = verify.compatible(frames, colors, 9, 16, 20, 42)
        for i in range(20, 28):
            result = check(frames[i : i + 1], colors[i : i + 1])
            for name in batch:
                self.assertEqual(result[name][0], batch[name][i - 20])
        self.assertFalse(batch["neural"][6])
