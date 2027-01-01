import unittest

import numpy as np
import torch

from spill_object import examples, learn, replace
from spill_object_report import apply


class SpillTests(unittest.TestCase):
    def test_partial_hint_and_reproducibility(self):
        images = np.random.default_rng(42).integers(0, 255, (3, 96, 96, 3), dtype="B")
        parts = [(i, 48, 48) for i in range(3)]
        x, y = examples(images, parts, 12, 42, count=8)
        self.assertEqual(x.shape, (8, 7, 80, 80))
        self.assertTrue(((0 <= y) & (y <= 1)).all())
        self.assertTrue((x[:, 6].sum((1, 2)) > 0).all())
        self.assertTrue((x[:, 6].sum((1, 2)) < y[:, 0].sum((1, 2))).all())
        before = torch.get_rng_state()
        a, b = [learn((x, y), 42, steps=2)(x) for _ in range(2)]
        torch.testing.assert_close(a, b)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_size_checks(self):
        for mode in ("all", "outside", "cross"):
            self.assertFalse(replace([40, 80], 0, 18, mode))
        self.assertTrue(replace([40, 80], 100, 90, "cross"))
        self.assertTrue(replace([40, 80], 10, 30, "cross"))
        for area in (40, 60, 80):
            self.assertFalse(replace([40, 80], 100, area, "outside"))
        self.assertFalse(replace([40, 80], 100, 20, "cross"))

    def test_coverage(self):
        data = ["demo", 42, [1, 4, 0, [4, 10], {"x": [9, 8, 12]}]]
        table = {"x": [9, 6, 40]}
        self.assertEqual(apply(data, table, "cross"), data[-1][-1])
        with self.assertRaises(ValueError):
            apply(data, {"x": [10, 6, 40]}, "cross")

    def test_selective_large_object_review(self):
        from unittest.mock import Mock

        from spill_object import SpillObject

        model = SpillObject()
        model.areas = [20, 40]
        mask = np.arange(100) < 52
        original = np.arange(100) < 80
        model.propose = Mock(return_value=mask)
        empty = np.zeros_like(mask)
        self.assertIs(model.predict(None, empty), empty)
        model.propose.assert_not_called()
        self.assertIs(model.predict(None, original), mask)
        self.assertIs(model.predict(None, mask), mask)
        model.propose.return_value = np.arange(100) < 40
        self.assertIs(model.predict(None, original), original)

    def test_strip_clues(self):
        images = np.full((2, 96, 96, 3), 120, "B")
        x, y = examples(images, [(0, 48, 48)], 12, 42, count=40, wide=True)
        self.assertTrue(torch.isfinite(x).all())
        self.assertTrue((x[:, 6].sum((1, 2)) > 0).all())
        self.assertTrue(((0 <= y) & (y <= 1)).all())
