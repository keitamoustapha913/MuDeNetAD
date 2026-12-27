import unittest

import cv2 as cv
import numpy as np
import torch

from normal_parts.motif_core import (
    calibrate,
    cavity,
    choose,
    example,
    learn,
    render,
    response,
    source,
)
from normal_parts.motif_core_results import compare


class TestCore(unittest.TestCase):
    def setUp(self):
        template = np.zeros((48, 48), "B")
        cv.rectangle(template, (3, 4), (43, 41), 200, -1)
        template[11:32, 10:31] = 25
        self.template = template
        self.core = cavity(template)
        self.limits = [125, 110, 0.7, 0.5]

    def test_find_enclosed_region(self):
        self.assertEqual(self.core.sum(), 441)
        self.assertTrue(self.core[12, 12])
        self.template[:, 16] = 0
        with self.assertRaises(ValueError):
            cavity(self.template)

    def test_training(self):
        patch, mask = example(self.template, self.core, np.random.default_rng(16))
        self.assertFalse(mask[~self.core].any())
        self.assertTrue((patch != self.template).any())
        state = torch.random.get_rng_state()
        net = learn([self.template], self.core, 7, steps=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        field = response(net, self.core, [patch])
        self.assertEqual(field.shape, (1, 48, 48))
        self.assertFalse(field[0, ~self.core].any())

    def test_calibration(self):
        obs = (
            np.array([[10, 10, 0.8], [50, 60, 0.55]]),
            np.stack([self.template] * 2),
            [0, 0, 0.4],
        )
        limits = calibrate(self.core, [obs])
        self.assertAlmostEqual(limits[0], 25)
        self.assertEqual(limits[2], 0.8)
        self.assertIsNone(source(limits, limits))
        with self.assertRaises(ValueError):
            calibrate(self.core, [])

    def test_gates(self):
        def pick(stats, prior, area):
            return choose(stats, self.limits, 400, {"learned": area}, prior)

        self.assertIsNone(pick([40, 115, 0.5, 0.75], 0, 0))
        self.assertIsNone(pick([40, 115, 0.5, 0.42], 1000, 0))
        self.assertEqual(pick([40, 115, 0.5, 0.42], 500, 0), "inner")
        self.assertEqual(pick([130, 50, 0.5, 0.6], 0, 4), "partial")
        self.assertEqual(pick([130, 50, 0.5, 0.6], 0, 100), "inner")
        self.assertEqual(pick([40, 50, 0.9, 0.8], 0, 0), "margin")
        self.assertIsNone(pick([40, 50, 0.9, 0.8], 100, 0))

    def test_render(self):
        mask = render((120, 100), np.array([43.5, 53.5]), self.core)
        np.testing.assert_array_equal(mask[30:78, 20:68], self.core)

    def test_missing_evidence(self):
        rows = {"a": {"b": [50, 0, 0]}}
        rec = {
            "limits": self.limits,
            "size": 400,
            "images": {"b": [50, [40, 50, 0.9, 0.8], {}]},
        }
        with self.assertRaises(ValueError):
            compare(rows, {"a": rec})
