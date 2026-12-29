import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_material_presence as presence


class PresenceTest(unittest.TestCase):
    def test_wrap_and_rotation(self):
        region = np.ones((10, 10), bool)
        for shift in (0, 45, 91):
            sample = (np.tile([179, 1], (4, 10, 5)) + shift) % 180
            center, floor = presence.reference(sample[:3], sample[3:], region)
            self.assertFalse(presence.missing(sample[0, region], center, floor))
            self.assertTrue(
                presence.missing(sample[0, region][:1].repeat(100), center, floor)
            )

    def test_optional_range_is_not_required(self):
        region = np.ones((10, 10), bool)
        train = np.full((3, 10, 10), 25)
        train[:, :, :4] = 10
        val = np.full((1, 10, 10), 25)
        ref = presence.reference(train, val, region)
        self.assertFalse(presence.missing(val.ravel(), *ref))

    def test_missing_region_localizes_only_its_code(self):
        image = np.zeros((80, 80, 3), "B")
        area = np.ones((20, 20), bool)
        mask = np.zeros((10, 10), bool)
        mask[3:7, 3:7] = True
        p = np.zeros((1, 10, 10, 2), "f")
        p[0, 3:7, 3:5, 1] = 1
        floor = presence.tails(np.full(20, 30), 30)
        with patch.object(presence.codes, "encode", return_value=p):
            result = presence.predict(image, None, [(mask, 1, area, 30, floor)])
        self.assertTrue(result["fixed_presence"][32, 48])
        self.assertFalse(result["material_presence"][32, 48])
        self.assertTrue(result["material_presence"][32, 32])

    def test_no_regions_no_alarm(self):
        self.assertFalse(presence.predict(np.zeros((40, 40, 3), "B"), None, []))
