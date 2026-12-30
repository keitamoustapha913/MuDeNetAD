import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts import site_template_radius as sizes


class TemplateRadiusTests(unittest.TestCase):
    def test_radius_comes_from_peak_not_crop_width(self):
        for size in (17, 23):
            y, x = np.indices((size, size)) - size // 2
            bank = np.rint(np.hypot(y, x))
            for r in (3, 6):
                self.assertEqual(sizes.radius((bank == r).astype("f")), r)

    def test_flat_template_declines(self):
        ref = Mock(template=np.ones((33, 33)))
        self.assertIsNone(sizes.SizeReview.fit(ref, None, 42))

    def setUp(self):
        self.image = np.zeros((80, 80, 3), "B")
        self.large = Mock(strength=0.65)
        self.large.pop.radius = 10
        self.mask = np.ones((80, 80), bool)
        self.model = sizes.SizeReview(self.large, None, 0.95, 13, 16, 2)
        self.points = np.array([[1, 35, 40]])
        self.views = np.zeros((1, 80, 128), "f")

    def options(self, strength, inner, score):
        with (
            patch.object(sizes.scale, "sample", return_value=(self.points, self.views)),
            patch.object(
                sizes.scale,
                "edgestats",
                return_value=(np.array([strength]), np.array([inner])),
            ),
            patch.object(sizes.scale, "holepred", return_value=np.array([score])),
            patch.object(sizes.radial, "band", return_value=self.mask),
        ):
            return self.model.predict(self.image)

    def test_small_needs_all_three_checks(self):
        self.large.review.return_value = [None, ~self.mask]
        for inputs in [(0.94, 8, 3), (1, 13, 3), (1, 8, 2)]:
            self.assertEqual(self.options(*inputs), (None, None, None))
        self.assertIs(self.options(1, 8, 3)[2], self.mask)

    def test_large_takes_priority(self):
        self.large.review.return_value = [None, self.mask]
        _, a, b = self.options(1, 8, 3)
        self.assertIs(a, self.mask)
        self.assertIs(b, a)
