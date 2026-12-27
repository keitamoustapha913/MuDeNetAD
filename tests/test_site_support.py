import unittest

import numpy as np

from normal_parts.site_support import fit, proposal, select, thickness, views
from normal_parts.site_support_results import apply


class SupportTest(unittest.TestCase):
    def test_select(self):
        self.assertIsNone(select(0.6, 0.6, 0.7, 10, 12))
        self.assertIsNone(select(0.9, 0.6, 0.7, 13, 12))
        self.assertEqual(select(0.9, 0.6, 0.7, 10, 12), 1)
        self.assertEqual(select(0.9, 0.6, 0.2, 10, 12), 0)

    def test_axis(self):
        x = np.zeros((200, 420, 3), np.uint8)
        x[45:155, 30:110] = 180
        x[45:155, 310:390] = 180
        x[50:150, 60:110] = (0, 100, 255)
        x[50:150, 310:360] = (0, 100, 255)
        x[90:100, 100:320] = (0, 100, 255)
        models = []
        for im, axis in ((x, 0), (x.transpose(1, 0, 2), 1)):
            found = (100, axis)
            self.assertEqual(thickness(im, found), 10)
            self.assertEqual(len(views(im, found)), 2)
            model = fit([im] * 2, found, 42, steps=1)
            rec = proposal(im, found, model)
            self.assertEqual(rec[-1][1].shape, im.shape[:2])
            models.append(rec)
        np.testing.assert_array_equal(models[0][-1][1].T, models[1][-1][1])

    def test_preserve(self):
        rows = {"n": {"a": [70, 50, 80], "b": [20, 0, 0]}}
        data = {
            "n": {
                "7": [
                    0.5,
                    {
                        "a": [0.9, 0.2, 0.9, [5, 6], [20, 30], 15],
                        "b": [0.8, 0.7, 0.25, [10, 20], [20, 70], 10],
                    },
                    12,
                ]
            }
        }
        self.assertEqual(
            apply(rows, data, "7")["n"], {"a": [70, 50, 80], "b": [20, 10, 20]}
        )
        with self.assertRaises(ValueError):
            apply(rows, {}, "7")
