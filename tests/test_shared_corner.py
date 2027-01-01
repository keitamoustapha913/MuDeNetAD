import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts.shared_corner import Corner, extrapolate


class CornerTests(unittest.TestCase):
    def setUp(self):
        y, x = np.ogrid[:140, :170]
        self.body = (y >= 10) & (x >= 12) & (y < 130) & (x < 158)
        self.loss = self.body & (x + y <= 62)
        self.patch = self.loss & (y >= 13) & (x >= 15)
        self.image = np.zeros((*self.body.shape, 3), "B")

    def fit(self, mask, k=0):
        fp = SimpleNamespace(depth=np.rot90(self.body, k), center=None, radius=None)
        with patch(
            "normal_parts.shared_corner.background",
            return_value=np.rot90(~self.body | self.loss, k),
        ):
            return np.rot90(
                extrapolate(np.rot90(self.image, k), np.rot90(mask, k), fp), -k
            )

    def test_all_corners_grow_inside_edges(self):
        for k in range(4):
            result = self.fit(self.patch, k)
            self.assertTrue(result[self.patch].all())
            self.assertGreater(result.sum(), self.patch.sum())
            self.assertFalse(result[~self.body].any())
            np.testing.assert_array_equal(result, self.fit(self.patch))

    def test_empty_and_tiny(self):
        for mask in [
            np.zeros_like(self.patch),
            self.patch & (np.indices(self.patch.shape)[0] < 17),
        ]:
            np.testing.assert_array_equal(self.fit(mask), mask)

    def test_interior(self):
        mask = np.roll(self.patch, 30, axis=0)
        np.testing.assert_array_equal(self.fit(mask), mask)

    def test_keep_existing_warnings(self):
        model = Corner(
            SimpleNamespace(
                predict=lambda image: self.patch,
                depth=self.body,
                center=None,
                radius=None,
            ),
            4,
        )
        prior = self.patch.copy()
        prior[90, 90] = True
        with patch(
            "normal_parts.shared_corner.background", return_value=~self.body | self.loss
        ):
            for value in model.options(self.image, prior).values():
                self.assertTrue(value[prior].all())

    def test_requires_existing_corner_warning(self):
        model = Corner(SimpleNamespace(predict=lambda image: self.patch), 4)
        for mask in [np.zeros_like(self.patch), self.body & ~self.patch]:
            for value in model.options(self.image, mask).values():
                np.testing.assert_array_equal(mask, value)
