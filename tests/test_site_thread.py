import unittest

import numpy as np

from normal_parts import site_thread as st
from normal_parts.site_thread_results import merge


class TestThread(unittest.TestCase):
    def setUp(self):
        self.lines = np.float32(
            [[8, 8, 35, 8], [35, 12, 8, 12], [72, 8, 98, 8], [72, 12, 98, 12]]
        )
        self.x = np.arange(4, dtype="f")[:, None]

    def test_single_high_edge_cannot_trigger(self):
        def net(x):
            return np.float32([8, -1, 1, 1])

        self.assertFalse(st.propose(net, 2, self.lines, self.x, (32, 110)).any())
        self.assertTrue(
            st.propose(net, 2, self.lines, self.x, (32, 110), single=True).any()
        )

    def test_disconnected_pair_is_excluded(self):
        m = st.trace(self.lines, 0, (32, 110), np.ones(4))
        self.assertTrue(m[10, 20])
        self.assertFalse(m[:, 60:].any())

    def test_score_uses_only_neighbors(self):
        scores = st.paired(lambda x: np.float32([8, 2, 1, 1]), self.lines, self.x)
        np.testing.assert_array_equal(scores, [5, 5, 1, 1])

    def test_insertion_does_not_change_input(self):
        im = np.zeros((128, 128, 3), "B")
        a, ends, w = st.insert(im, np.random.default_rng(42))
        self.assertTrue(a.any())
        self.assertFalse(im.any())
        self.assertTrue(((ends >= 0) & (ends < 128)).all())
        self.assertGreater(w, 0)

    def test_existing_prediction_kept(self):
        m = np.eye(10, dtype=bool)
        self.assertIs(st.inspect(None, None, None, None, m), m)

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            merge({"test": {}}, {}, "pooled")

    def test_limit_ignores_synthetic_scores(self):
        v = np.array([1.0, 2.0])
        self.assertEqual(st.calibrate(lambda a: a, (v, 10 * v, 2 * v, None)), 4.0)
