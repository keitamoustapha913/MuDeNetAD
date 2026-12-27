import unittest

import numpy as np

from normal_parts.site_shell import outline, profiles, refine
from normal_parts.site_shell_results import apply


class ShellTest(unittest.TestCase):
    def test_recovers_boundaries(self):
        shape = (180, 180)
        c = (80, 100)
        true = outline(shape, c, 55, 24 / 55)
        im = np.repeat((true.astype("uint8") * 200)[..., None], 3, axis=2)
        proposed = refine(im, c, 37)
        self.assertGreater((true & proposed).sum() / (true | proposed).sum(), 0.9)
        self.assertFalse(proposed[100, 80])

    def test_flat_patch_fallback(self):
        im = np.full((120, 120, 3), 100, np.uint8)
        center = np.array([[60, 50]])
        v = profiles(im, center, np.array([25]))
        self.assertEqual(v.shape, (1, 3, 46))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_array_equal(
            refine(im, center[0], 25), outline(im.shape[:2], center[0], 25)
        )

    def test_replay_preserves_other_photos(self):
        rows = {"a": {"p": [50, 2, 2], "q": [0, 0, 0]}, "b": {"r": [30, 20, 20]}}
        rec = [6, [40, 40], 25, *([[40, 55]] * 5)]
        d = {"a": {"rows": {"p": {"42": rec}, "q": {}}}, "b": None}
        out = apply(rows, d, "42")
        self.assertEqual(out["a"]["p"], [50, 40, 55])
        self.assertEqual(out["b"], rows["b"])
        self.assertEqual(apply(rows, d, "7"), rows)
        with self.assertRaises(ValueError):
            apply(rows, {}, "42")
