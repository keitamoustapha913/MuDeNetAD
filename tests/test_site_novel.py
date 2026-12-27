import unittest

import numpy as np
import torch

from normal_parts.site_novel import (
    calibrate,
    examples,
    fields,
    fit,
    keys,
    learn,
    select,
    small,
)
from normal_parts.site_novel_results import apply


class NovelTest(unittest.TestCase):
    def test_histogram_and_learning(self):
        im = small(
            np.random.default_rng(42).integers(0, 256, (120, 140, 3), dtype=np.uint8)
        )
        for k, n in keys(im):
            self.assertGreaterEqual(k.min(), 0)
            self.assertLess(k.max(), n)
        hist = learn([im])
        x, y = examples(hist, [im])
        self.assertEqual(x.shape, (16, 6, 40, 40))
        self.assertFalse(y[::4].any())
        self.assertTrue(y[1::4].any())
        nets = {7: fit((x, y), 7, steps=1)}
        self.assertTrue(
            torch.isfinite(torch.tensor(calibrate(hist, nets, [im])[7])).all()
        )
        self.assertEqual(fields(hist, im, nets)[7].shape, (192, 192))

    def test_calibration(self):
        self.assertTrue(select(1.1, 1.3, 20, 0, 500, "spatial"))
        self.assertFalse(select(1.1, 1.2, 20, 0, 500, "spatial"))
        self.assertFalse(select(1.1, 1.3, 20, 1, 500, "spatial"))
        self.assertFalse(select(1, 2, 50, 0, 500))
        self.assertTrue(select(1.1, 2, 50, 0, 500))
        self.assertFalse(select(2, 2, 0, 0, 500))

    def test_selection_uses_no_overlap(self):
        old = {"n": {"a": [90, 0, 0], "b": [90, 0, 0]}}
        data = {
            "n": [
                500,
                {"a": {"7": [2, 2, [], [10, 40]]}, "b": {"7": [2, 2, [], [0, 40]]}},
            ]
        }
        result = apply(old, data, "7", "blank", 3)
        self.assertEqual(result["n"], {"a": [90, 10, 40], "b": [90, 0, 40]})
        self.assertEqual(old["n"]["a"], [90, 0, 0])
        with self.assertRaises(ValueError):
            apply(old, {}, "7")
