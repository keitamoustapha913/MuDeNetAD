import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_axis_fragment import Fragment
from normal_parts.site_break import BreakCheck, complete, directions, extension, weakest


class BreakTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((15, 32), bool)
        self.body[5:10, 4:19] = True
        self.tail = np.zeros_like(self.body)
        self.tail[6:9, 19:29] = True
        self.image = np.zeros((64, 64, 3), "B")
        self.fragment = Fragment(self.body, self.image, 1, self.tail * 60)

    def test_learn_extension_from_appearance_and_ignore_flat_views(self):
        np.testing.assert_array_equal(extension(self.body, self.tail * 60), self.tail)
        self.assertIsNone(extension(self.body, self.tail * 0))
        self.assertIsNone(extension(self.body, None))
        self.assertIsNone(extension(self.tail, self.body * 60))
        self.assertIsNone(BreakCheck.learn(self.fragment, None, []))

    def test_skip_missing_inventory_and_normal_matches(self):
        mass = SimpleNamespace(typical=[1], threshold=1, weights=np.arange(512))
        self.assertIsNone(weakest(self.image, mass, self.body, directions(1)))
        self.image[20:25, 30:45] = 255
        coverage, mask = weakest(self.image, mass, self.body, directions(1))
        self.assertEqual(coverage, 1)
        self.assertEqual(mask.sum(), 75)
        model = BreakCheck.learn(self.fragment, mass, [self.image])
        self.assertIsNone(model.predict(self.fragment, mass, self.image))

    def test_visible_extension_changes_which_end_is_reconstructed(self):
        mask = np.zeros(self.image.shape[:2], bool)
        mask[30:35, 25:35] = True
        rotation = directions(1)[:1]
        no_tail = complete(mask, self.image, self.fragment, self.tail, rotation)
        self.assertTrue(no_tail[32, 45])
        image = self.image.copy()
        image[32, 35:47] = 200
        kept = complete(mask, image, self.fragment, self.tail, rotation)
        self.assertTrue(kept[32, 20])
        self.assertFalse(kept[32, 45])

    def test_validation_uses_median_of_usable_views(self):
        with patch(
            "normal_parts.site_break.weakest",
            side_effect=[None, (0.2, None), (0.9, None), (1.0, None)],
        ):
            model = BreakCheck.learn(self.fragment, Mock(), range(4))
        self.assertAlmostEqual(model.limit, 0.72)
