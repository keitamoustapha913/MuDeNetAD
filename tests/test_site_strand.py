import unittest
from unittest.mock import patch

import numpy as np
import torch

from normal_parts import site_strand as st


class StrandTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((128, 144, 3), "B")
        self.empty = np.zeros(self.image.shape[:2], bool)
        self.trace = self.empty.copy()
        self.trace[40:45, 21:92] = True
        self.model = (None,) * 5

    def test_examples_are_repeatable_and_keep_healthy_pixels(self):
        a = st.example(self.image, np.random.default_rng(42))
        b = st.example(self.image, np.random.default_rng(42))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (9, 25, 129))
        self.assertFalse(self.image.any())
        self.assertTrue((a[-1] > 0).any())
        self.assertTrue((a[-1] == 0).any())

    def test_fit_and_mapping(self):
        bank = st.samples([self.image], np.random.default_rng(42))
        state = torch.get_rng_state()
        net = st.fit(bank, 42, steps=1)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        field = st.probability(self.image, self.trace, net)
        self.assertEqual(field.shape, self.empty.shape)
        self.assertGreater(field[42, 50], 0)
        self.assertEqual(field[100, 80], 0)

    def test_skip_missing_and_degenerate_proposals(self):
        point = self.empty.copy()
        point[0, 0] = True
        for p in (self.empty, point):
            for q in st.options(None, None, self.image, self.empty, p):
                np.testing.assert_array_equal(p, q)

    def test_keep_large_disjoint_and_smaller_warnings(self):
        disjoint = self.empty.copy()
        disjoint[70:80, 20:100] = True
        with patch.object(st, "inspect", return_value=self.trace):
            for p in (disjoint, ~self.empty, self.trace):
                for q in st.options(self.model, None, self.image, p, p):
                    self.assertIs(p, q)

    def test_replace_coarse_warning_and_reject_disconnected_output(self):
        p = self.empty.copy()
        p[35:48, 20:100] = True
        refined = self.trace.copy()
        refined[42, 92:95] = True
        with (
            patch.object(st, "inspect", return_value=self.trace),
            patch.object(st, "probability", side_effect=[refined, ~self.trace]),
        ):
            baseline, learned = st.options(self.model, None, self.image, p, p)
            np.testing.assert_array_equal(baseline, self.trace)
            np.testing.assert_array_equal(learned, refined)
            _, fallback = st.options(self.model, None, self.image, p, p)
            np.testing.assert_array_equal(fallback, self.trace)
