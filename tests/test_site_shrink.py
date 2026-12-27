import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_shrink as sh
from normal_parts.site_shrink_results import apply


class TestShrink(unittest.TestCase):
    def test_distinguish_partial_and_complete(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            x = torch.ones((16, 48, 48))
            altered, y = sh.simulate(x)
            self.assertTrue((altered[y == 1].sum((1, 2)) < 48**2).all())
            self.assertTrue((altered[y == 1][:, 24, 24] > 0.99).all())
            self.assertTrue(torch.equal(x[3::4], altered[3::4]))
            self.assertEqual(y.sum(), 4)

    def test_compact_uses_only_discovered_part(self):
        p = np.zeros((80, 120), bool)
        p[10:58, 20:68] = True
        p[30:38, 40:48] = False
        z = sh.compact(np.ones_like(p), p)
        np.testing.assert_array_equal(z, p[10:58, 20:68])

    def test_distinct_coverage_controls(self):
        x = np.ones((1, 1, 48, 48), "f")
        x[0, 0, :24, 24:] = 0
        np.testing.assert_array_equal(sh.quadrants(x)[0, 0], [[1, 0], [1, 1]])

    def test_empty_and_unqualified_are_preserved(self):
        old = np.zeros((48, 48), bool)
        self.assertIs(sh.refine(lambda im: 1 / 0, None, old), old)
        with patch.object(sh, "compartments", return_value=(0, [old])):
            self.assertIsNone(sh.learn([], [], 7))
        self.assertIs(sh.refine(None, None, old), old)

    def test_only_confirmed_proposal_replaces_warning(self):
        old = np.eye(10, dtype=bool)
        mask = ~old
        self.assertIs(sh.refine(lambda im: {"healthy": mask}, None, old), old)
        self.assertIs(sh.refine(lambda im: {"contrast": mask}, None, old), mask)
        r = {"a": [10, 2, 4], "b": [10, 0, 0]}
        out = apply(r, {"a": [10, 8, 9], "b": [10, 8, 9]})
        self.assertEqual(out, {"a": [10, 8, 9], "b": [10, 0, 0]})
        with self.assertRaises(ValueError):
            apply(r, {"a": [11, 3, 4]})
