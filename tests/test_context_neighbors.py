import unittest

import numpy as np

from normal_parts.context_neighbors import split_examples
from normal_parts.context_neighbors_results import compare


class TestContextNeighbors(unittest.TestCase):
    def test_selects_opposite_contexts(self):
        codes = np.arange(24).reshape(-1, 1)
        near, far = split_examples(codes, np.array([-1]))
        self.assertEqual(set(near), set(range(6)))
        self.assertEqual(set(far), set(range(18, 24)))

    def test_separate_shrinking_from_filling(self):
        prior = {"a": [10, 0, 0], "b": [10, 6, 9]}
        masks = {"expected_0.5": [3, 6], "expected_1.0": [2, 2]}
        record = {"limits": {"0": 2.0}, "images": {k: [10, masks] for k in prior}}
        rows = compare(prior, record)
        self.assertEqual(rows["fallback_expected_0.5"], dict(prior, a=[10, 3, 6]))
        self.assertEqual(rows["narrow_expected_0.5"], dict(prior, b=[10, 3, 6]))
        masks["closer_0.5"] = [1, 2]
        with self.assertRaises(ValueError):
            compare(prior, record)
        masks["closer_1.0"] = [0, 1]
        with self.assertRaises(ValueError):
            compare(prior, record)

    def test_scene_preserves_correspondence_and_normalizes_histogram(self):
        from normal_parts.context_neighbors import descriptor, ordered

        centers = np.array([[0, 1], [9, 9]])
        points = ordered(centers[::-1], centers)
        np.testing.assert_array_equal(points, centers)
        hist = np.array([[3.0, 4.0]])
        row = descriptor(points[None], hist, 3)
        np.testing.assert_allclose(row[0, -2:], [0.6, 0.8])
        np.testing.assert_allclose(row, descriptor(2 * points[None], hist * 3, 6))
