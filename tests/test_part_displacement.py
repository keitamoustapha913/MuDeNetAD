import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import part_displacement as pd
from normal_parts.part_displacement_results import combine


class DisplacementTests(unittest.TestCase):
    def test_constant_surface_has_no_edit(self):
        image = np.full((55, 61, 3), 111, "B")
        row = [(0, image, None)]
        self.assertFalse(pd.statistics([row] * 9))
        x, y = pd.practice(pd.statistics([row] * 10)[0])
        self.assertEqual(x.shape, (24, 12, 24, 24))
        self.assertTrue(torch.isfinite(x).all())
        self.assertFalse(y.any())

    def test_visible_edit_only(self):
        x = torch.rand(8, 28, 30, 3)
        f, y = pd.practice((x, x.mean(0), x.std(0)))
        self.assertGreater(y.sum(), 0)
        self.assertLess(y.sum(), y.numel())
        self.assertTrue(torch.isfinite(f).all())

    def test_threshold_and_projection(self):
        mask = np.zeros((4, 5), "B")
        mask[2, 3] = 1
        matrix = np.float32([[1, 0, 1], [0, 1, 2]])
        rows = [(0, 5, mask, matrix)]
        self.assertFalse(pd.project(rows, {0: 5}, (8, 9), 0).any())
        a = pd.project(rows, {0: 4}, (8, 9), 0)
        self.assertEqual(a.sum(), 1)
        self.assertTrue(a[4, 4])
        np.testing.assert_array_equal(pd.project(rows, {0: 4}, (9, 8), 1), a.T)

    def test_prior_and_refinement_gate(self):
        model = pd.Inspector()
        prior = np.eye(10, dtype=bool)
        self.assertIs(model.predict(None, prior), prior)
        model.bridge = unittest.mock.Mock(axis=0)
        model.registration = model.net = model.groups = None
        model.limits = {0: 2}
        empty = np.zeros_like(prior)
        with (
            patch.object(pd, "aligned", return_value=[None]),
            patch.object(pd, "proposals", return_value=[(0, 2, None, None)]),
            patch.object(pd, "refine") as retry,
        ):
            self.assertFalse(model.predict(np.zeros((10, 10, 3), "B"), empty).any())
            retry.assert_not_called()

    def test_replay(self):
        items = {"a": (7, [[0, 0], [0, 0]]), "b": (7, [[0, 0], [2, 4]])}
        entry = [{"0": 5}, {"a": [7, 5, 8], "b": [7, 6, 6]}]
        record = {"42": entry, "7": entry}
        rows = combine(items, record, 7)
        self.assertEqual(rows["a"][1][-1], [5, 8])
        self.assertEqual(rows["b"][1][-1], [2, 4])
        for row in ([7, 8, 9], [7, 2, 1], [8, 1, 1], [7, 0, 0]):
            entry[1]["a"] = row
            with self.assertRaises(ValueError):
                combine(items, record, 7)
