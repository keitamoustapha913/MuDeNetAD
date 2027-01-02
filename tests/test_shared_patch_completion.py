import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import shared_patch_completion as study


class CompletionTest(unittest.TestCase):
    def setUp(self):
        self.crop = np.full((80, 80, 3), 120, "B")
        self.mark = np.zeros((80, 80), bool)
        self.mark[:4, :4] = True

    def test_corner_window_keeps_original_scale(self):
        features = study.feature(self.crop, self.mark)
        self.assertEqual(features.shape, (32, 32, 13))
        np.testing.assert_array_equal(features[:, :, 9], self.mark[:32, :32])
        self.assertTrue(np.isfinite(features).all())

    def test_growth_requires_overlap_and_keeps_initial_pixels(self):
        field = np.full(self.mark.shape, -30.0)
        field[3:8, 3:8] = -2
        field[11:, 11:] = 1
        np.testing.assert_array_equal(study.grow(field, self.mark, -1), self.mark)
        expected = self.mark.copy()
        expected[3:8, 3:8] = True
        np.testing.assert_array_equal(study.grow(field, self.mark, -3), expected)
        self.assertFalse(study.grow(field, self.mark & False, -3).any())

    def test_examples_are_reproducible_after_swapping_group_labels(self):
        a, b = [self.crop], [self.crop + 10]
        rows = study.examples({0: a, 1: b}, 42)
        self.assertEqual(len(rows), 6)
        for (x, y), (u, v) in zip(rows, study.examples({1: a, 0: b}, 42), strict=True):
            np.testing.assert_array_equal(x, u)
            np.testing.assert_array_equal(y, v)
            self.assertTrue((y & (x[:, :, 9] > 0)).any())
        self.assertTrue((self.crop == 120).all())

    def test_only_shape_only_warnings_can_expand(self):
        base, gate = Mock(), Mock()
        base.calibration.triggers.return_value = {"joint": self.mark}
        check = study.Check(base, gate)
        check.completion = Mock()
        with patch.object(
            study, "logits", return_value=np.full(self.mark.shape, -2.0)
        ) as predict:
            for accepted, texture in [(False, False), (True, True), (True, False)]:
                gate.accept.return_value = {"joint": accepted, "texture": texture}
                result = dict(check.patches(0, self.crop, self.mark.astype("f"), 80))
                if not accepted:
                    self.assertFalse(result)
                else:
                    np.testing.assert_array_equal(result["strict"], result["original"])
                    self.assertEqual(result["joint"].all(), not texture)
                self.assertEqual(predict.called, accepted and not texture)

    def test_prior_is_untouched(self):
        result = study.Check(None, None).options(None, self.mark)
        for mask in result.values():
            self.assertIs(mask, self.mark)
