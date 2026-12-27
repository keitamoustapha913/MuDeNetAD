import unittest

import numpy as np

from normal_parts.hairline import (
    calibrate,
    describe,
    outline,
    practice,
    predict,
    reference,
    select,
)
from normal_parts.hairline_results import replay


class HairlineTests(unittest.TestCase):
    def test_simulation_keeps_context_and_increases_dark_detail(self):
        raw = np.zeros((16, 6, 17, 17), dtype="f")
        raw[:, :2] = 200
        changed = practice(raw, np.random.default_rng(42))
        np.testing.assert_array_equal(changed[:, 1:], raw[:, 1:])
        self.assertTrue((changed[:, 0, 8, 8] < 200).all())
        self.assertTrue((describe(changed)[:, 0] > describe(raw)[:, 0]).all())

    def test_no_batch_effect_at_central_features(self):
        raw = np.random.default_rng(7).uniform(0, 200, (4, 6, 17, 17)).astype("f")
        np.testing.assert_allclose(
            describe(raw), np.vstack([describe(row[None]) for row in raw])
        )

    def test_outline_follows_dark_line(self):
        im = np.full((64, 64, 3), 200, "B")
        im[32, 25:40] = 50
        mask = outline(im, (32, 32), 0)
        self.assertEqual(mask.sum(), 15)
        self.assertGreater(outline(im, (32, 32)).sum(), 15)
        self.assertFalse(outline(im, (0, 0)).any())
        self.assertIs(predict(None, None, None, mask), mask)

    def test_color_and_local_control(self):
        cut = [5, 1, 7, 0.1]
        values = [[6, 3, 8, 0.05], [4, 2.1, 4, 0.2]]
        self.assertEqual(select(values, cut, "color"), 0)
        self.assertEqual(select(values, cut), 1)
        values[1][2] = -1
        self.assertIsNone(select(values, cut, "joint"))
        self.assertEqual(select(values, cut, "local"), 1)

    def test_calibration_and_direct_prediction(self):
        rng = np.random.default_rng(42)
        normals = rng.integers(217, 224, size=(24, 64, 64, 3), dtype=np.uint8)
        ref = reference(normals[:16])
        cut = calibrate(ref, normals[16:])
        empty = np.zeros((64, 64), bool)
        for im in normals[16:]:
            self.assertFalse(predict(ref, cut, im, empty).any())
        broken = normals[16].copy()
        broken[31, 24:40] = 100
        self.assertTrue(predict(ref, cut, broken, empty)[31, 32])
        self.assertFalse(empty.any())

    def test_counts_and_coverage(self):
        rows = {"a": {"x": [8, 0, 0], "y": [8, 1, 2]}}
        proposal = [8, [[4, 2.1, 4, 0.2]], {"0": [[2, 2], [3, 4], [4, 6]]}]
        data = {"a": {"cut": [5, 1, 7, 0.1], "images": {"x": proposal, "y": proposal}}}
        out = replay(rows, data)
        self.assertEqual(out["a"], {"x": [8, 4, 6], "y": [8, 1, 2]})
        proposal[-1].clear()
        with self.assertRaises(ValueError):
            replay(rows, data)
