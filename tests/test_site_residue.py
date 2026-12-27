import unittest

import numpy as np

from normal_parts.site_residue import (
    SIDE,
    attributes,
    index,
    offsets,
    outline,
    score,
    training_set,
)
from normal_parts.site_residue_results import apply


class ResidueTest(unittest.TestCase):
    def test_constant_surface_and_bin_bounds(self):
        im = np.full((SIDE, SIDE, 3), 255, np.uint8)
        f = attributes(im)
        self.assertEqual(f[:, :, 3].max(), 0)
        keys = index(im) + offsets()
        self.assertEqual(len(np.unique(keys)), 16)
        self.assertLess(keys.max(), 16 * 32**3 * 16)
        self.assertEqual(keys.min() // 16, 32**3 - 1)

    def test_texture_at_same_average_color(self):
        im = np.full((SIDE, SIDE, 3), 128, np.uint8)
        patch = im.copy()
        patch[::2] = 80
        patch[1::2] = 176
        self.assertGreater(
            attributes(patch)[..., 3].mean(), attributes(im)[..., 3].mean()
        )

    def test_peak_and_outline(self):
        field = np.zeros((21, 21), "f")
        field[5:10, 5:10] = 2
        self.assertEqual(score(field), 2)
        self.assertEqual(outline(field, (21, 21)).sum(), 25)
        with self.assertRaises(ValueError):
            training_set([])

    def test_agreement_does_not_depend_on_overlap(self):
        prior = {"p": {"k": [100, 0, 0], "q": [200, 2, 10]}}
        rec = [1.05, [0, 20], [0, 10], [0, 4]]
        d = {"p": {"k": {"42": rec}, "q": {"42": rec, "7": rec}}}
        self.assertEqual(apply(prior, d, "42", "agree", 2), prior)
        d["p"]["k"]["7"] = rec
        self.assertEqual(apply(prior, d, "42", "agree", 2)["p"]["k"], [100, 0, 10])
        with self.assertRaises(ValueError):
            apply(prior, {}, "42")

    def test_decisions(self):
        from normal_parts.site_residue import choose

        r = {"raw42": [1.6], "raw7": [1.5]}
        self.assertEqual(choose(0, 0, r), "same")
        self.assertEqual(choose(5, 20, r), "same")
        self.assertEqual(choose(5, 21, r), "spot")
        self.assertEqual(choose(50, 5, {}), "other")
        self.assertEqual(choose(50, 0, r), "same")
        r["raw7"] = [1.6]
        self.assertEqual(choose(0, 0, r), "spot")

    def test_live_and_replay(self):
        from unittest.mock import patch

        from normal_parts.site_residue import inspect
        from normal_parts.site_residue_results import resolve

        a = np.zeros((10, 10), bool)
        b = np.ones_like(a)
        r = {"raw42": (2, b.astype("f")), "raw7": (2, b.astype("f"))}
        with patch("normal_parts.site_residue.proposals", return_value=[r, {}, {}]):
            masks = list(
                inspect(None, dict.fromkeys(r), [], [], [a, b, b], [a, a, a], 42)
            )
        self.assertEqual([m.sum() for m in masks], [100, 100, 100])
        x = {"n": {"a": [90, 0, 0], "b": [90, 90, 100]}}
        y = {"n": {"a": [90, 0, 0], "b": [90, 10, 10]}}
        d = {"n": {"a": {k: [2, [90, 100]] for k in r}, "b": {}}}
        self.assertEqual(
            resolve(x, y, d, "42")["n"], {"a": [90, 90, 100], "b": [90, 10, 10]}
        )
