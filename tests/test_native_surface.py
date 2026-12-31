import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
import torch

from normal_parts import native_surface as ns
from normal_parts.native_surface_results import compare


class SurfaceTests(unittest.TestCase):
    def test_native_texture_survives_feature_extraction(self):
        image = np.repeat(
            ((np.indices((128, 128)).sum(0) % 2) * 255).astype("uint8")[..., None],
            3,
            axis=2,
        )
        small = cv.resize(image, (64, 64), interpolation=cv.INTER_AREA)
        mask = np.ones((64, 64), bool)
        native = ns.inputs(ns.describe(image, mask))
        reduced = ns.inputs(ns.describe(small, mask))
        self.assertEqual(native.shape, reduced.shape)
        np.testing.assert_array_equal(native[..., :9], reduced[..., :9])
        self.assertGreater(native[..., 12].min(), reduced[..., 12].max())

    def test_test_and_validation_descriptors_do_not_train_model(self):
        a = np.ones((8, 8, 21), "f")
        data = {Path("train/good/0.png"): a}
        first = ns.fit(data, 7, steps=2)
        data[Path("test/good/0.png")] = a * 30
        data[Path("validation/good/0.png")] = a * 100
        second = ns.fit(data, 7, steps=2)
        for left, right in zip(first.parameters(), second.parameters(), strict=True):
            self.assertTrue(torch.equal(left, right))
        with self.assertRaises(ValueError):
            ns.calibrate(first, {})

    def test_disjoint_regions_abstain(self):
        a = np.eye(4, dtype=bool)
        b = np.fliplr(a)
        self.assertIsNone(ns.consensus(a, b))
        b[0, 0] = True
        np.testing.assert_array_equal(ns.consensus(a, b), a | b)

    def test_live_preserves_earlier_mask_and_requires_strict_threshold(self):
        mask = np.ones((32, 32), bool)
        previous = np.zeros_like(mask)
        models = [(None, 1, 1), (None, 2, 2)]
        self.assertIs(ns.inspect(models, mask, (), mask), mask)
        f = np.eye(8, dtype="f")
        with patch.object(ns, "fields", return_value=[f, f, f * 3]):
            self.assertIs(ns.inspect(models, mask, [None, None], previous), previous)
            models[0] = (None, 0, 1)
            pred = ns.inspect(models, mask, [None, None], previous)
            self.assertEqual(pred.sum(), 128)

    def setUp(self):
        self.base = {"a": (12, [[0, 0], [0, 0], [1, 1]])}

        def run(index, h, a):
            peaks = [0] * 3
            peaks[index] = 2
            opts = [None] * 3
            opts[index] = [h, a]
            return {"42": {"limits": [1] * 3, "images": {"a": [12, peaks, opts]}}}

        self.record = {
            "native": run(1, 6, 9),
            "reduced": run(2, 5, 7),
            "intersection": {"42": {"a": [3, 4]}},
        }

    def test_union_uses_inclusion_exclusion(self):
        self.assertEqual(compare(self.base, self.record, 42)["a"][1][-1], [8, 12])
        self.record["intersection"]["42"]["a"] = [0, 0]
        self.assertEqual(compare(self.base, self.record, 42)["a"][1][-1], [0, 0])
        self.base["a"][1][1] = [2, 5]
        self.assertEqual(compare(self.base, self.record, 42)["a"][1], [[2, 5]] * 8)

    def test_invalid_intersections_fail(self):
        for joint in ({}, {"a": [6, 6]}, {"a": [1, 4]}, {"a": [3, 2]}):
            self.record["intersection"]["42"] = joint
            with self.assertRaises(ValueError):
                compare(self.base, self.record, 42)

    def test_threshold_check(self):
        self.record["native"]["42"]["limits"][1] = 2
        with self.assertRaises(ValueError):
            compare(self.base, self.record, 42)
