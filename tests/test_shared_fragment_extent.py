import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from normal_parts.shared_fragment_extent import (
    Inspector,
    Ranker,
    describe,
    difference,
    example,
    proposals,
    records,
)


class FragmentExtentTest(unittest.TestCase):
    def test_selects_reference_without_using_the_center(self):
        image = np.zeros((64, 64, 3), np.uint8)
        image[25:39, 25:39] = 240
        refs = np.zeros((4, 64, 64, 3), np.uint8)
        refs[3] = image
        refs[3, 0, 0] = 1
        score = difference(image, refs)
        self.assertAlmostEqual(score[0, 0], 0)
        self.assertGreater(score[32, 32], 6)

    def test_disconnected_material_is_excluded(self):
        field = np.float32([[4, 3, 1, 0, 4]])
        prompt = np.array([[True, False, False, False, False]])
        masks = list(proposals(field, prompt))
        np.testing.assert_array_equal(masks[1], [[1, 1, 1, 0, 0]])
        for m in masks:
            self.assertTrue(m[0, 0])
            self.assertFalse(m[0, -1])
        self.assertTrue(np.isfinite(describe(field, prompt, masks)).all())

    def test_full_frame_has_finite_features(self):
        field = np.ones((64, 64), "f")
        prompt = field > 0
        x, y = records(field, prompt, prompt)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(y, 1)

    def test_artificial_hint_is_contained_in_target(self):
        rng = np.random.default_rng(42)
        images = rng.integers(256, size=(16, 80, 96, 3), dtype=np.uint8)
        for irregular in (True, False):
            field, prompt, truth = example(images, rng, irregular=irregular)
            self.assertTrue(prompt.any())
            self.assertFalse((prompt & ~truth).any())
            self.assertTrue(np.isfinite(field).all())

    def test_previous_nonempty_mask_bypasses_review(self):
        base = Mock()
        base.base.predict.return_value = np.eye(2, dtype=bool)
        inspector = Inspector(base, None, None)
        self.assertIs(inspector.predict(None), base.base.predict.return_value)
        base.review.options.assert_not_called()

    def test_empty_border_and_flat_reference_abstain(self):
        image = np.zeros((160, 160, 3), np.uint8)
        bank = np.zeros((3, 80, 80, 3), np.uint8)
        ranker = Ranker(None, 1)
        warning = np.zeros(image.shape[:2], bool)
        for i in [None, 0, 80]:
            warning.fill(False)
            if i is not None:
                warning[i : i + 4, i : i + 4] = True
            self.assertIs(ranker.options(image, bank, warning)["learned"], warning)

    def test_live_overlay_preserves_every_original_pixel(self):
        image = np.zeros((160, 160, 3), np.uint8)
        image[60:100, 60:100] = 150
        bank = np.zeros((3, 80, 80, 3), np.uint8)
        warning = np.zeros(image.shape[:2], bool)
        warning[70:90, 70:90] = True
        ranker = Ranker(None, 1)
        with patch.object(ranker, "choose", return_value=1):
            result = ranker.options(image, bank, warning)
        self.assertEqual(warning.sum(), 400)
        self.assertGreater(result["learned"].sum(), 400)
        self.assertTrue(result["learned"][warning].all())

    def test_fixed_rule_uses_best_mean_source_overlap(self):
        x = np.ones((3, 7, 12), "f")
        y = np.zeros((3, 7), "f")
        y[:, 3] = 1
        state = torch.get_rng_state()
        ranker = Ranker.learn([(x, y)], 7)
        self.assertEqual(ranker.fixed, 3)
        torch.testing.assert_close(state, torch.get_rng_state())
