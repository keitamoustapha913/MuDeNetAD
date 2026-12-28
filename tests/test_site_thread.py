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

    def test_shared_classifiers_and_collection_specific_limits(self):
        from unittest.mock import patch

        def response(features):
            return features[:, 0]

        def record(limit):
            return (
                np.full((2, 6), limit - 1),
                np.full((3, 6), limit + 100),
                np.full((1, 6), limit),
                np.zeros((20, 30)),
            )

        records = {"first": record(3), "second": record(8)}
        with patch.object(st, "fit", return_value=response) as fit:
            models = st.shared(records, 42)
        self.assertEqual(fit.call_count, 2)
        for call in fit.call_args_list:
            self.assertEqual(len(call.args[0]), 2)
            self.assertIs(call.args[0][0], records["first"])
            self.assertIs(call.args[0][1], records["second"])
        self.assertIs(models["first"][3], models["second"][3])
        self.assertEqual(models["first"][4], 3)
        self.assertEqual(models["second"][4], 8)

    def test_standalone_preserves_prior_and_handles_blank_photo(self):
        prior = np.eye(16, dtype=bool)
        self.assertTrue(all(m is prior for m in st.options(None, None, prior)))
        image = np.zeros((80, 80, 3), "B")
        masks = st.options(
            (np.zeros((80, 80), "f"), None, 0, None, 0), image, np.zeros((80, 80), bool)
        )
        self.assertEqual(len(masks), len(st.NAMES))
        self.assertFalse(any(mask.any() for mask in masks))

    def test_standalone_context_and_pair_controls(self):
        from unittest.mock import patch

        def net(x):
            return np.float32([8, 2, 1, 1])

        def reduced(x):
            return np.zeros(4, "f")

        image = np.zeros((32, 110, 3), "B")
        prior = np.zeros(image.shape[:2], bool)
        with (
            patch.object(st, "segments", return_value=self.lines),
            patch.object(st, "describe", return_value=self.x),
        ):
            no_context, single, paired = st.options(
                (None, reduced, 2, net, 6), image, prior
            )
        self.assertFalse(no_context.any())
        self.assertTrue(single.any())
        self.assertFalse(paired.any())
        self.assertFalse(prior.any())
