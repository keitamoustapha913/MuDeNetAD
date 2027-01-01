import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_density import ScaleReview, features, large_shift
from normal_parts.shared_density_report import check


class ScaleTest(unittest.TestCase):
    def test_constant_image_features(self):
        image = np.full((64, 80, 3), 100, "B")
        f = features(image).numpy()
        self.assertEqual(f.shape, (16, 20, 36))
        np.testing.assert_array_equal(f[..., ::12], 100)
        self.assertTrue(np.isfinite(f).all())

    def test_shift_requires_persistent_size(self):
        for mid, broad, score, expected in [
            (10000, 15000, 2, True),
            (10000, 5000, 2, False),
            (10000, 30000, 2, False),
            (1500, 2000, 2, False),
            (10000, 12000, 1, False),
        ]:
            with self.subTest(mid=mid, broad=broad, score=score):
                self.assertEqual(
                    large_shift({"local1_3": (0.5, mid), "local2_3": (score, broad)}),
                    expected,
                )
        self.assertFalse(large_shift({}))

    def test_preserve_prior_and_skip_ineligible(self):
        model = Mock()
        prior = Mock()
        mask = np.ones((10, 20), bool)
        prior.predict.return_value = mask
        self.assertIs(ScaleReview(prior, model).predict(None), mask)
        model.options.assert_not_called()
        mask[:] = False
        self.assertIs(ScaleReview(prior, None).predict(None), mask)

    def test_returns_narrower_warning(self):
        prior = Mock()
        prior.predict.return_value = np.zeros((120, 120), bool)
        model = Mock()
        broad = np.ones((120, 120), bool)
        mid = broad.copy()
        mid[90:] = False
        model.options.return_value = [
            ("local1_3", (0.5, mid)),
            ("local2_3", (2, broad)),
        ]
        self.assertIs(ScaleReview(prior, model).predict(None), mid)

    def test_archive_rejects_bad_counts(self):
        base = {"photo": [10, 1, 2]}
        for rows in ({}, {"photo": [5, {}]}, {"photo": [10, {"local1_3": [1, 4, 3]}]}):
            with self.assertRaises(ValueError):
                check(base, rows)
