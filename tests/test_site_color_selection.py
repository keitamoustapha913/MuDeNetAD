import unittest
from unittest.mock import Mock

import numpy as np

from normal_parts.site_color_selection import choose, edits, select


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.images = np.full((5, 25, 30, 3), [20, 90, 150], dtype="B")
        self.area = np.zeros(self.images.shape[1:3], bool)
        self.area[3:17, 8:28] = True

    def test_edit_is_interior_deterministic_and_preserves_brightness(self):
        for (im, mark), (again, _) in zip(
            edits(self.images, self.area), edits(self.images, self.area), strict=True
        ):
            self.assertTrue(mark.any())
            self.assertTrue(self.area[mark].all())
            np.testing.assert_array_equal(im, again)
            np.testing.assert_array_equal(im.max(2), self.images[0].max(2))
            np.testing.assert_array_equal(im[~mark], self.images[0][~mark])
            self.assertTrue((im[mark] == 150).all())
        self.assertTrue((self.images[..., 0] == 20).all())

    def test_only_overlapping_alarms_count_and_empty_ties_keep_first(self):
        a, b = Mock(), Mock()
        a.seeds.return_value = [~self.area]
        b.seeds.side_effect = lambda x: [x[..., 0] == 150]
        best, hits = choose([a, b], self.images, self.area)
        self.assertIs(best, b)
        np.testing.assert_array_equal(hits, [0, 5])
        self.assertIs(choose([a, b], [], self.area)[0], a)
        self.assertEqual(select([(None, None)] * 2, self.images), ((None, None), []))

    def test_strip_agreement_uses_interior_coordinates(self):
        a, b = Mock(), Mock()
        for model in (a, b):
            model.group.return_value = 0
            model.limits = np.ones((1, 3))

        def maps(image):
            changes = image[:, 2:-2, 0] == 150
            return np.stack([changes, changes, changes]) * 2

        a.maps.side_effect = lambda x: maps(x) * np.array([1, 1, 0])[:, None, None]
        b.maps.side_effect = maps
        best, hits = choose([a, b], self.images[:, :, :9])
        self.assertIs(best, b)
        np.testing.assert_array_equal(hits, [0, 5])
