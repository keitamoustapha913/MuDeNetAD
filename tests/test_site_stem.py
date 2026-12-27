import unittest
from unittest.mock import Mock, patch

import numpy as np

from normal_parts.site_stem import Stem, stemangle
from normal_parts.site_stem_results import apply


class StemTests(unittest.TestCase):
    @patch("normal_parts.site_stem.candidates")
    def test_neighbor(self, candidates):
        candidates.return_value = np.zeros((2, 120, 17, 30), "B")
        scores = stemangle(np.ones((17, 30)), None, np.array([[0, 0], [40, 0]]), 20)
        self.assertEqual(scores[0, 0], -1)
        self.assertEqual(scores[1, 60], -1)
        self.assertEqual(scores[0, 60], 0)
        self.assertEqual(scores[1, 0], 0)

    def test_replay_preserves_other_sources(self):
        proposed = {"a": [5, [0, 0], [4, 6]]}
        initial = {"a": [5, 1, 7]}
        dense = {
            "details": {"a": [[2, 1, 0]]},
            "validation": [[[2, 1, 1]]],
            "methods": {"length": initial},
        }
        base = {"a": [None, initial["a"]]}
        self.assertEqual(apply(initial, proposed, dense, base)["a"], [5, 4, 6])
        dense["details"]["a"][0][2] = 2
        self.assertEqual(apply(initial, proposed, dense, base), initial)
        self.assertEqual(apply({"a": [5, 0, 0]}, proposed, dense, base)["a"], [5, 4, 6])

    @patch("normal_parts.site_stem.extent_dense")
    def test_equal_area_different_pixels(self, dense):
        prior = np.eye(3, dtype=bool)
        dense.observe.return_value = [[2, 1, 0]]
        dense.outline.return_value = prior[::-1]
        inventory = Mock(limits=[None, None, 1], dense=[None])
        model = Stem(None, None)
        self.assertIs(model.predict(np.zeros((3, 3, 3)), prior, inventory), prior)
        inventory.inspect.assert_not_called()


class IntegrationTests(unittest.TestCase):
    def test_unrelated_route(self):
        from normal_parts.site_mobile_review import MobileReview

        self.assertIsNone(MobileReview.learn(object(), [], [], 7))

    def test_extra_precedes_length(self):
        from normal_parts.site_mobile_review import MobileReview

        ranked, aligned = Mock(), Mock()
        old = np.eye(2, dtype=bool)
        model = MobileReview(Mock(), ranked, aligned)
        ranked.predict.return_value = ~old
        self.assertIs(model.predict(None, old), ranked.predict.return_value)
        aligned.predict.assert_not_called()
        ranked.predict.return_value = old
        self.assertIs(model.predict(None, old), aligned.predict.return_value)


class CoverageTests(unittest.TestCase):
    def test_each_photo_once_and_strict_thresholds(self):
        from normal_parts.site_stem_results import logical_coverage

        a = {"logical_anomalies/a": [5, 4, 5], "structural_anomalies/b": [5, 0, 0]}
        b = {
            "logical_anomalies/a": [8, 4, 8],
            "logical_anomalies/b": [9, 9, 9],
            "logical_anomalies/c": [3, 1, 3],
        }
        self.assertEqual(logical_coverage({"a": a, "b": b}), (4, 1, 1))
