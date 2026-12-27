import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_spill as sp


class TestSpill(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((2, 32, 32), "f")
        self.a[0, 6:24, 6:24] = 1
        self.b = self.a[::-1].copy()
        self.limits = [np.array([0.9, 0.9])] * 2
        self.shape = (128, 128)

    def test_agreement_required_on_same_region(self):
        self.assertIsNone(sp.propose([self.a, self.b], self.limits, self.shape))
        self.assertIsNone(sp.propose([self.a, self.a * 0.8], self.limits, self.shape))
        self.assertTrue(
            sp.propose([self.a, self.a * 0.8], self.limits, self.shape, "either").any()
        )

    def test_whole_exchange_abstains(self):
        both = self.a + self.b
        self.assertIsNone(sp.propose([both, both], self.limits, self.shape))

    def test_smoothed_projection(self):
        out = sp.propose([self.a, self.a], self.limits, self.shape)
        self.assertEqual(out.shape, self.shape)
        self.assertTrue(out[60, 60])
        self.assertFalse(out[0, 0])

    def test_healthy_ceiling_is_strict(self):
        self.assertIsNone(sp.propose([self.a, self.a], [np.ones(2)] * 2, self.shape))

    def test_only_update_existing_alarms(self):
        blank = np.zeros(self.shape, bool)
        self.assertIs(sp.refine(lambda im: 1 / 0, None, blank, None), blank)
        with patch.object(sp, "compartments", return_value=(0, [blank])):
            self.assertIsNone(sp.learn([], []))

    def test_limit_is_learned_component_area(self):
        self.assertTrue(sp.local(300, 10))
        self.assertFalse(sp.local(400, 10))
        self.assertTrue(sp.local(400, 12))
        self.assertFalse(sp.local(0, 12))

    def test_replay_restricts_both_pairs(self):
        from normal_parts.site_spill_results import select

        old = {"a": [10, 2, 4], "b": [10, 4, 10]}
        props = {"a": [10, 8, 12], "b": [10, 10, 500]}
        for mode in ("extra", "consensus"):
            self.assertEqual(
                select(old, {"consensus": props}, [{"42": 10}, props], "42", mode),
                {"a": [10, 8, 12], "b": old["b"]},
            )
