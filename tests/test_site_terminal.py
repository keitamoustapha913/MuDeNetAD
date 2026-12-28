import unittest
from unittest.mock import patch

import numpy as np

from normal_parts import site_terminal as st


class TerminalTests(unittest.TestCase):
    def test_patch_rotates_with_object(self):
        im = np.zeros((250, 250, 3), "B")
        im[90:110, 80:109] = 220
        a = st.sample(im, np.array([[45, 100]]), np.array([[1.0, 0.0]]))
        b = st.sample(np.rot90(im), np.array([[100, 204]]), np.array([[0.0, -1.0]]))
        np.testing.assert_array_equal(a, b)

    def test_outline_follows_scale_and_direction(self):
        for d in (np.array([0.5, 0]), np.array([0.0, -1.0]), np.array([-1.0, 0.0])):
            p = np.array([160, 160])
            m = st.draw((320, 320), p, d)
            self.assertTrue(m[tuple((p + 96 * d).astype(int)[::-1])])
            self.assertFalse(m[160, 160])

    def test_both_edges_must_be_wide(self):
        a = np.zeros((2, 65, 149), "B")
        a[:, 25:40, 4:86] = 195
        a[:, 8:57, 102:124] = 200
        a[0, 8:18, 102:124] = 0
        with patch.object(st, "predict", return_value=np.ones(2)):
            scores, wide = st.measures(None, a, a[0])
        np.testing.assert_array_equal(wide, [False, True])
        self.assertTrue(np.isfinite(scores).all())

    def test_bypass_and_no_candidates(self):
        model = st.Terminal(None, None, 115, 20, 0)
        im = np.zeros((200, 200, 3), "B")
        for v in (False, True):
            prior = np.full(im.shape[:2], v)
            self.assertTrue(all(x is prior for x in model.options(im, prior)))
        self.assertIsNone(st.Terminal.learn(None, [], [], 42))

    def test_width_can_reject_higher_score(self):
        model = st.Terminal(None, None, 115, 20, 0)
        prior = np.zeros((200, 200), bool)
        r = (
            np.zeros((2, 65, 149), "B"),
            np.array([[20, 40], [20, 140]]),
            np.array([[1.0, 0.0], [1.0, 0.0]]),
        )
        scores = np.array([3.0, 2.0]), np.array([False, True])
        with (
            patch.object(st, "candidates", return_value=r),
            patch.object(st, "measures", return_value=scores),
        ):
            raw, wide = model.options(None, prior)
        self.assertTrue(raw[40, 116])
        self.assertTrue(wide[140, 116])
        self.assertFalse(wide[40, 116])

    def test_constant_patch_does_not_match(self):
        a = np.ones((1, 65, 149), "B")
        self.assertEqual(st.correlation(a, a[0])[0], 0)
