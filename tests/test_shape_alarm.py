import unittest
from unittest.mock import Mock

import cv2 as cv
import numpy as np

from normal_parts.shape_alarm import InteriorContrast, ShapeInspector, project
from normal_parts.shape_alarm_results import restore


class ShapeAlarmTests(unittest.TestCase):
    def test_interior_prediction_depends_on_outer_material(self):
        im = np.full((48, 48), 40, np.uint8)
        cv.circle(im, (24, 24), 17, 190, 6)
        tiles = np.repeat(im[None], 4, 0)
        model = InteriorContrast.learn(im, tiles, tiles)
        self.assertIsNone(model.estimate(im))
        altered = im.copy()
        altered[21:27, 20:29] = 210
        expected = model.estimate(altered)
        self.assertTrue(expected[24, 24])
        self.assertFalse(expected[24, 41])
        np.testing.assert_array_equal(
            model.encode(im[None], model.core)[0],
            model.encode(altered[None], model.core)[0],
        )

    def test_no_enclosed_region(self):
        im = np.zeros((48, 48), np.uint8)
        self.assertIsNone(InteriorContrast.learn(im, im[None], im[None]))

    def test_translation_keeps_xy_order(self):
        tile = np.zeros((48, 48), bool)
        tile[23, 23] = True
        output = project(tile, (100.5, 50.5), (78, 128))
        np.testing.assert_array_equal(np.argwhere(output), [[50, 100]])

    def test_keeps_previous_warning(self):
        base, net = Mock(), Mock()
        mask = np.ones((5, 5), bool)
        base.predict.return_value = mask
        inspector = ShapeInspector(base, net)
        self.assertIs(inspector.predict(None), mask)
        net.predict.assert_not_called()
        base.predict.return_value = ~mask
        self.assertIs(inspector.predict(None), net.predict.return_value)

    def test_replay_replaces_only_empty_group(self):
        ref = {"x": [[0, 4095], [1, 1], [0, 2]]}
        changes = restore(
            ref, {}, {"x": [[[0], [2, 0, 0]]]}, {"x": [[2, 1, 1], ["bend"]]}
        )
        self.assertEqual(changes["x"], [[[0], [2, 1, 1]]])
        with self.assertRaises(ValueError):
            restore(ref, {}, {}, {})
