import unittest
from types import SimpleNamespace

import numpy as np

from normal_parts.shared_part_split import (
    Splits,
    narrow,
    profile,
    relative,
    segment,
    synthetic,
    windows,
)


class PartSplitTests(unittest.TestCase):
    def test_interior_and_rotation(self):
        image = np.zeros((80, 80), "B")
        image[20:60, 25:55] = 200
        image[37:42, 25:55] = 20
        s, *_ = profile(image, image > 0, np.array([1.0, 0.0]), 15, 100)
        t, *_ = profile(
            np.rot90(image), np.rot90(image) > 0, np.array([0.0, -1.0]), 15, 100
        )
        np.testing.assert_allclose(s, t)
        self.assertLess(s.min(), 0.1)
        self.assertGreater(s.max(), 0.75)
        self.assertIsNone(profile(image, image == 255, np.array([1.0, 0.0]), 15, 100))

    def test_synthetic_gaps(self):
        a, b = synthetic([np.ones(30, "f")], 15, 7)
        self.assertTrue((a >= b).all())
        self.assertTrue((a > b).any(1).all())
        np.testing.assert_array_equal(a[:, [0, -1]], b[:, [0, -1]])
        np.testing.assert_allclose(relative(b), relative(0.5 * b))
        self.assertTrue(np.isfinite(relative(b * 0)).all())
        self.assertEqual(windows(a[0], 15).shape, (1, 15))

    def test_position_and_stretch(self):
        region = np.ones((40, 10), bool)
        s = np.ones(30, "f")
        s[11] = 0
        record = (s, np.zeros(2), np.array([0.0, 1.0]), 3)
        mask = narrow(region, record, 15, lambda w: -w, 2)
        self.assertTrue(mask[14].all())
        self.assertEqual(mask.sum(), 150)
        self.assertTrue(narrow(region, (np.ones(34), *record[1:]), 15, None, 2).all())

    def test_preserve_prior(self):
        check = Splits(
            [], [], 0, SimpleNamespace(methods={}), SimpleNamespace(step=None), 7
        )
        self.assertEqual(check.locate(None, None, np.zeros(2)), {})
        check.methods = {"test": None}
        self.assertIsNone(check.locate(None, None, np.ones(2))["test"])

    def test_localize_synthetic_gap(self):
        a, b = synthetic([np.ones(32, "f")], 15, 42)
        predict = segment(a, b, 42)
        row = a[0].copy()
        row[6:9] = 0.1
        self.assertIn(predict(row[None])[0].argmax(), [6, 7, 8])

    def test_require_two_signals_on_same_region(self):
        check = Splits.__new__(Splits)
        check.step = 5
        check.stretch = 1
        check.methods = ("relative_split", "stretched", "confirmed_split")
        check.scores = {"relative_split": lambda w: -w.min(1)}
        check.limits = {"relative_split": -0.4}
        check.segmenter = lambda w: -w
        region = np.ones((16, 12), bool)

        def record(n, dip):
            signal = np.ones(n)
            signal[n // 2] = dip
            return signal, np.zeros(2), np.array([0, 1]), 0

        check.extract = lambda im, x: [(region, record(12, 0.1))]
        self.assertIs(check.locate(None, None, region * 0)["confirmed_split"], region)
        check.extract = lambda im, x: [
            (region, record(12, 0.9)),
            (~region, record(10, 0.1)),
        ]
        self.assertIsNone(check.locate(None, None, region * 0)["confirmed_split"])
