import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.shared_free_space import Inspector, Review, coordinates


class FreeSpaceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((80, 100, 3), "B")
        self.image[10:70, 15:85] = 90
        self.area = np.zeros(self.image.shape[:2], bool)
        self.area[20:60, 25:75] = True
        self.hull = self.area.copy()
        self.hull[:30] = False
        self.review = Review(
            self.area,
            self.hull,
            self.area.astype("B"),
            coordinates(self.image),
            self.image[:, :, 0].copy(),
            50,
            3,
        )
        self.image[30:40, 40:50] = 240

    def test_existing_part_is_excluded_from_either_search_mask(self):
        for prior in (self.area, self.hull):
            result = self.review.options(self.image, prior)["joint"]
            self.assertFalse(result[35, 45])
            self.assertTrue(result[25, 35])
            self.assertEqual(result.sum(), self.area.sum() - 100)

    def test_equal_size_unrelated_warning_is_unchanged(self):
        prior = np.roll(self.area, 1, axis=0)
        self.assertIs(self.review.options(self.image, prior)["joint"], prior)

    def test_no_new_alarm_or_lost_alarm(self):
        blank = np.zeros_like(self.area)
        self.assertIs(self.review.options(self.image, blank)["joint"], blank)
        self.assertIs(
            self.review.options(np.zeros_like(self.image), self.area)["joint"],
            self.area,
        )
        self.image[self.area] = 255
        self.assertIs(self.review.options(self.image, self.area)["joint"], self.area)

    def test_follows_translation(self):
        result = self.review.options(np.roll(self.image, 5, axis=1), self.area)
        np.testing.assert_array_equal(result["frame"], np.roll(self.area, 5, axis=1))

    def test_no_recurring_set(self):
        self.assertIsNone(Review.learn([], [], 42))
        base = Mock()
        base.predict.return_value = self.hull
        self.assertIs(Inspector(base, None).predict(self.image), self.hull)
