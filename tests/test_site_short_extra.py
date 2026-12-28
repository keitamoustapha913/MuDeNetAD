import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.site_short_extra import ShortExtra, project, strength


class ShortExtraTest(unittest.TestCase):
    def setUp(self):
        pattern = np.zeros((15, 60), "B")
        pattern[4:11, :31] = 1
        self.span = SimpleNamespace(
            weak=0.5,
            limits=(np.array([30, 50]), 3, 2),
            dense=(None, None, None, 8, [pattern, pattern]),
        )
        y, x = np.indices(pattern.shape)
        grids = np.stack(
            [np.stack([x + 10, y + i], axis=2) for i in (0, 20, 40)]
        ).astype("f")
        self.record = np.array([3, 2, 1.5]), np.array([50, 30, 18]), grids
        self.image = np.zeros((64, 80, 3), "B")
        self.blank = np.zeros(self.image.shape[:2], bool)

    def test_require_two_full_candidates_and_a_separate_short_one(self):
        self.assertEqual(strength(self.span, self.record), 1.5)
        scores, _, grids = self.record
        for other in ([50, 18, 18], [50, 30, 27], [50, 30, 1]):
            self.assertEqual(strength(self.span, (scores, other, grids)), -np.inf)
        grids[2] = grids[0]
        self.assertEqual(strength(self.span, self.record), -np.inf)

    def test_project_along_axis_and_preserve_covered_part(self):
        mask = project(self.blank.shape, self.span, self.record)
        expected = self.blank.copy()
        expected[44:51, 10:29] = True
        np.testing.assert_array_equal(mask, expected)
        model = ShortExtra(1)
        self.assertIs(model.review(self.span, self.image, mask, self.record), mask)
        np.testing.assert_array_equal(
            model.review(self.span, self.image, self.blank, self.record), expected
        )

    def test_validation_maximum_is_strict(self):
        with patch(
            "normal_parts.site_short_extra.extent_dense.observe",
            return_value=self.record,
        ):
            model = ShortExtra.learn(self.span, [self.image])
            self.assertEqual(model.limit, 1.5)
            self.assertIs(model.predict(self.span, self.image, self.blank), self.blank)
            self.record[0][2] = 1.6
            self.image[45:49, 10:32] = 255
            self.assertTrue(model.predict(self.span, self.image, self.blank)[47, 31])
        self.assertIsNone(ShortExtra.learn(None, [self.image]))
