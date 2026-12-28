import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_chromatic_review import coherent
from normal_parts.site_stationary_review import alternatives, stationary


class TestStationaryReview(unittest.TestCase):
    def test_area_filters_components_separately(self):
        image = np.zeros((20, 20), bool)
        image[:5, :5] = True
        image[6:10, :6] = True
        image[15:, :4] = True
        out = coherent(image)
        self.assertEqual(out.sum(), 25)
        self.assertTrue(out[:5, :5].all())
        self.assertEqual(image.sum(), 69)

    def test_no_background_as_defect(self):
        mask = np.zeros((20, 20), bool)
        self.assertFalse(coherent(mask).any())
        self.assertTrue(coherent(~mask).all())

    @patch("normal_parts.site_stationary_review.learn")
    def test_validation_requires_whole_sets(self, learn):
        model = learn.return_value
        for failures in (1, 2):
            model.predict.side_effect = [
                (np.array([1, int(i >= failures)]),) for i in range(20)
            ]
            self.assertIs(
                stationary(None, range(20), None, 7), model if failures == 1 else None
            )

    def test_override_and_replacement(self):
        prior, site, color = np.eye(3, dtype=bool)
        model = Mock()
        model.predict.return_value = (None, None, site)
        a, b, c = alternatives(None, model, prior, color)
        np.testing.assert_array_equal(a, prior | color)
        for out in (b, c):
            np.testing.assert_array_equal(out, site | color)
        model.predict.return_value = (None, None, site & False)
        _, b, c = alternatives(None, model, prior, color)
        np.testing.assert_array_equal(b, prior | color)
        np.testing.assert_array_equal(c, color)
        for out in alternatives(None, None, prior, color):
            np.testing.assert_array_equal(out, prior | color)


class TestRotation(unittest.TestCase):
    def test_batch_and_single_image_use_same_coordinates(self):
        from normal_parts.site_stationary_rotate import rotate

        a = np.arange(60).reshape(4, 5, 3)
        b = rotate(np.stack([a, a + 100]))
        self.assertTrue(b.flags.c_contiguous)
        np.testing.assert_array_equal(b[0], rotate(a))
        np.testing.assert_array_equal(b[1, 4 - 3, 1], a[1, 3] + 100)
        np.testing.assert_array_equal(np.rot90(b[0], -1), a)
