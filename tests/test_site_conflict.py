import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from normal_parts import site_conflict as sc


class ConflictTests(unittest.TestCase):
    def setUp(self):
        self.shape = (140, 180)
        self.a = sc.disk(self.shape, (40, 40), 20)
        self.b = sc.disk(self.shape, (130, 60), 20)
        self.rest = np.zeros_like(self.a)
        self.rest[94:101, 120:161] = True
        self.model = sc.Conflict(
            SimpleNamespace(model=None), [80, 115], 20, int(self.a.sum()), 40
        )

    def test_isolate_one_disk_only(self):
        self.assertIsNone(sc.split(self.a, 20, self.a.sum()))
        self.assertIsNone(sc.split(self.a | self.b, 20, self.a.sum()))
        a, b = sc.split(self.a | self.rest, 20, self.a.sum())
        np.testing.assert_array_equal(a, self.a)
        np.testing.assert_array_equal(b, self.rest)

    def test_distinct_levels_required(self):
        rows = np.array([[80, 20, 90, 70, 0, level] for level in (32, 32, 44)], float)
        with patch.object(sc, "proposals", return_value=rows):
            self.assertFalse(sc.shafts(self.a, [80, 115], 20).any())
            rows[1, 5] = 56
            self.assertTrue(sc.shafts(self.a, [80, 115], 20)[70, 90])

    def test_deep_evidence_beats_border(self):
        q = np.full(self.shape, -30.0)
        depth = np.zeros(self.shape)
        q[self.a] = 10
        q[self.b] = 2
        depth[self.b] = 80
        np.testing.assert_array_equal(sc.opening(q, depth, 40), self.b)
        self.assertIsNone(sc.opening(q, depth, 80))

    def test_preserve_when_support_is_ambiguous(self):
        prior = self.a | self.rest
        for support in [prior, ~prior]:
            with patch.object(sc, "shafts", return_value=support):
                self.assertTrue(
                    all(x is prior for x in self.model.options(None, prior))
                )

    def test_confirmed_shaft_leaves_independent_part(self):
        with (
            patch.object(sc, "shafts", return_value=self.rest),
            patch.object(sc, "signal", return_value=None),
        ):
            for m in self.model.options(None, self.rest | self.a):
                np.testing.assert_array_equal(m, self.a)

    def test_only_expand_matching_opening(self):
        q = np.where(self.rest, 8.0, -10.0)
        d = np.full(self.shape, 80.0)
        with patch.object(sc, "signal", return_value=(q, d)):
            a, b, c = self.model.options(None, self.rest)
            self.assertIs(a, self.rest)
            self.assertIs(b, self.rest)
            self.assertTrue((c & ~self.rest).any())
            self.assertIs(self.model.options(None, self.a)[-1], self.a)

    def test_missing_dependencies(self):
        self.assertIsNone(sc.Conflict.learn(None, None, [], []))
