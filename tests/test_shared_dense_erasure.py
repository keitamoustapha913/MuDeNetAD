import unittest

import numpy as np
import torch

from normal_parts.shared_dense_erasure import (
    align,
    calibrated,
    evidence,
    fitcut,
    move,
    patches,
    predict,
)


class ErasureTest(unittest.TestCase):
    def test_registration_direction(self):
        ref = np.random.default_rng(1).integers(0, 256, (80, 96), dtype="B")
        shifted = move(ref, (3, -2))
        u, v = align(shifted, ref)
        self.assertEqual((u, v), (3, -2))
        np.testing.assert_array_equal(
            move(shifted, (-u, -v))[4:-4, 4:-4], ref[4:-4, 4:-4]
        )

    def test_reference_crop_matches_observation(self):
        x = np.random.default_rng(1).integers(0, 256, (48, 56), dtype="B")
        rows = patches(x[None], np.stack([x] * 3), np.random.default_rng(3), 8)
        self.assertEqual(rows.shape, (8, 4, 32, 32))
        np.testing.assert_array_equal(rows[:, 0], rows[:, 3])

    def test_distinct_components_cannot_share_evidence(self):
        fields = np.zeros((3, 40, 40), "f")
        fields[0, 2:7, 2:7] = 0.8
        fields[1, 2:5, 2:5] = 0.99
        fields[1, 21:31, 21:31] = 0.65
        fields[2, 21:31, 21:31] = 0.95
        limits, out = calibrated(fields, 1)
        self.assertAlmostEqual(limits[0], 7.5, places=5)
        self.assertFalse(out[0].any())
        self.assertEqual(out[1].sum(), 100)

    def test_uniform_negative(self):
        _, mass, peak = evidence(np.full((32, 32), 0.5, "f"))
        self.assertEqual(mass.max(), 0)
        self.assertEqual(peak.max(), 0)

    def test_repeatable(self):
        rows = np.random.default_rng(3).integers(0, 256, (8, 4, 32, 32), dtype="B")
        before = rows.copy()
        with torch.random.fork_rng(devices=[]):
            nets = [fitcut(rows, 3, steps=2) for _ in range(2)]
        a, b = [next(predict(net, rows[:1, 3], rows[0, :3])) for net in nets]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(rows, before)

    def test_only_review_blank(self):
        from normal_parts.shared_dense_erasure_report import compare_blank

        prior = np.zeros((2, 12, 16), bool)
        prior[0, 2, 2] = True
        extra = np.ones_like(prior)
        merged = compare_blank(prior, extra)
        np.testing.assert_array_equal(merged[0], prior[0])
        self.assertTrue(merged[1].all())

    def test_disjoint_calibration(self):
        fields = np.zeros((2, 10, 10), "f")
        with self.assertRaises(ValueError):
            calibrated(fields, 0)
        with self.assertRaises(ValueError):
            calibrated(fields, 2)

    def test_no_query_in_reference(self):
        from normal_parts.shared_dense_erasure import registered

        ref = np.random.default_rng(42).integers(0, 256, (32, 48), dtype="B")
        x = np.stack([ref] * 96 + [np.zeros_like(ref)] * 96)
        _, template, _ = registered(x, np.stack([ref] * 3))
        np.testing.assert_array_equal(template, np.stack([ref] * 3))

    def test_incomplete_training_rejected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from normal_parts.shared_dense_erasure import data

        with TemporaryDirectory() as path, self.assertRaises(ValueError):
            data(Path(path))
