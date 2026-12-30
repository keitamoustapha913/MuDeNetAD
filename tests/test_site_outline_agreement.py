import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_outline_agreement as review


class OutlineAgreementTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros((120, 180), bool)
        self.mask[50:70, 25:155] = True
        self.im = np.zeros((*self.mask.shape, 3), "B")

    def test_strip_requires_bright_contrast_on_both_sides(self):
        self.assertIsNone(review.strip(self.im, self.mask))
        self.im[47:73] = 100
        out = review.strip(self.im, self.mask)
        self.assertTrue(out[47:73, 25:155].all())
        self.assertFalse(out[:45].any())
        self.assertFalse(out[:, :24].any())
        self.im[:73] = 100
        self.assertIsNone(review.strip(self.im, self.mask))

    def test_rotation_and_edge_fallback(self):
        self.im[47:73] = 100
        out = review.strip(self.im, self.mask)
        np.testing.assert_array_equal(
            np.rot90(out), review.strip(np.rot90(self.im), np.rot90(self.mask))
        )
        self.assertIsNone(review.strip(self.im[35:], self.mask[35:]))

    def test_unstable_cut_keeps_prior_result(self):
        smaller = self.mask.copy()
        smaller[:, 90:] = False
        with patch.object(review, "cut", side_effect=[smaller, self.mask]):
            raw, stable = review.predict(self.im, self.mask, 23)
        self.assertIs(raw, self.mask)
        self.assertIsNone(stable)

    def test_repeated_cut_and_empty_fallback(self):
        self.mask[:, :65] = False
        self.mask[:, 115:] = False
        self.im[self.mask] = 150
        for _ in range(2):
            raw, stable = review.predict(self.im, self.mask, 23)
            np.testing.assert_array_equal(raw, self.mask)
            np.testing.assert_array_equal(stable, self.mask)
        for value in (True, False):
            self.assertEqual(
                review.predict(self.im, np.full_like(self.mask, value), 23),
                (None, None),
            )

    def test_changed_or_absent_outlines_skip_image_read(self):
        self.assertEqual(
            list(review.inspect([None, None], [1, 2], {0: self.mask}, 23)),
            [(None, None)] * 2,
        )
