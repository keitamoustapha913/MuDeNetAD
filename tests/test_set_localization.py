import unittest

import numpy as np

from set_localization import conflicts, project, rule


class SetLocalizationTest(unittest.TestCase):
    def test_count_decision_marks_overrepresented_group(self):
        normal = np.array([[[1, 0], [0, 1], [0, 0]], [[0, 0], [0, 0], [1, 1]]])
        learned = rule(normal, normal)
        self.assertEqual(learned, {"count": 1, "match": False})
        query = np.array([[[1, 1], [1, 0], [0, 0]], [[0, 1], [0, 1], [0, 1]]])
        np.testing.assert_array_equal(
            conflicts(query, learned), [[True, True, False], [True, True, True]]
        )
        self.assertIsNone(rule(normal, query)["count"])

    def test_matching_requires_multiple_normal_states(self):
        normal = np.array([[[0, 0], [0, 0]], [[0, 1], [0, 1]]])
        learned = rule(normal, normal)
        self.assertEqual(learned, {"count": None, "match": True})
        self.assertFalse(rule(normal, normal[:1])["match"])
        query = np.array([[[0, 0], [0, 1]], [[0, 1], [0, 1]]])
        np.testing.assert_array_equal(
            conflicts(query, learned), [[True, True], [False, False]]
        )

    def test_projection_is_permutation_invariant_and_clips_at_edges(self):
        pts = np.array([[0, 0], [10, 10], [18, 10]])
        flags = np.array([True, False, True])
        mask = project((20, 20), pts, flags, 4)
        self.assertTrue(mask[0, 0] and mask[10, 18])
        self.assertFalse(mask[10, 10])
        np.testing.assert_array_equal(
            mask, project((20, 20), pts[::-1], flags[::-1], 4)
        )
