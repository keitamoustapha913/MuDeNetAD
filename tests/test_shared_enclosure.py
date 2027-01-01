import unittest

import cv2 as cv
import numpy as np

from normal_parts import shared_enclosure as region
from normal_parts import shared_extras as extras
from normal_parts import shared_roaming as roaming
from normal_parts import shared_subtypes as sub


class EnclosureTests(unittest.TestCase):
    def test_selects_region_with_centers_even_when_smaller(self):
        image = np.zeros((80, 120), "B")
        image[10:60, 10:65] = 160
        image[30:50, 80:100] = 120
        points = np.array([[36, 90], [45, 94]])
        np.testing.assert_array_equal(
            region.enclosing_region(image, points), image == 120
        )

    def test_nonrectangular_region_rotates(self):
        image = np.zeros((80, 100), "B")
        cv.circle(image, (57, 42), 22, 160, -1)
        points = np.array([[40, 55], [39, 62]])
        area = region.enclosing_region(image, points)
        rotated = np.stack([99 - points[:, 1], points[:, 0]], 1)
        np.testing.assert_array_equal(
            np.rot90(area), region.enclosing_region(np.rot90(image), rotated)
        )
        self.assertFalse(area[21, 36])
        self.assertTrue(area[42, 57])

    def test_abstain_when_no_closed_region(self):
        image = np.zeros((60, 60), "B")
        points = np.array([[20, 12], [30, 40]])
        self.assertIsNone(region.enclosing_region(image, points))
        image[:, 5:50] = 130
        self.assertIsNone(region.enclosing_region(image, points))
        self.assertIsNone(region.enclosing_region(image, []))
        self.assertIsNone(region.discover(None, [], []))

    def test_update_shared_references_without_changing_original(self):
        old = np.zeros((10, 20), "B")
        moving = roaming.Moving(np.zeros((3, 3), "B"), 4, None, 0.2, old)
        types = sub.Subtypes(moving, (), 2, None, None, 0, 0, 0, 0, False)
        original = extras.Inspector(
            sub.Inspector(roaming.AdaptiveInspector(None, moving), types),
            extras.Extras(types, []),
        )
        new = region.adapt(original, np.ones_like(old))
        self.assertIs(new.base.types.moving, new.base.base.moving)
        self.assertIs(new.extras.types, new.base.types)
        self.assertTrue(new.base.types.moving.area.all())
        self.assertFalse(original.base.types.moving.area.any())
        self.assertIs(region.adapt(original, None), original)
