import unittest

import numpy as np

from normal_parts.site_hide import detail, split
from normal_parts.site_hide_results import apply


class MaskTest(unittest.TestCase):
    def test_mask_hides_both_pixel_and_nearby_filter_response(self):
        x = np.zeros((4, 32, 32, 3), np.uint8)
        x[:2, 10:21, 10:21] = 200
        means, variation, strong, hidden = split(x, np.array([0, 0, 1, 1]))
        self.assertEqual(len(means), 2)
        self.assertTrue(strong[10, 10])
        self.assertFalse(strong[9, 9])
        self.assertGreater(variation.max(), 0)
        self.assertTrue(np.all(detail(x, hidden).numpy() == 0))
        self.assertTrue(np.any(detail(x, np.zeros_like(hidden)).numpy() != 0))

    def test_validation_disagreement_disables_binary_gate(self):
        rows = {"x": {"a": [8, 1, 2]}, "y": {"b": [9, 0, 0]}}
        rec = {
            "n": 2,
            "keys": ["a"],
            "scores": {"7": [[0, 0, 0], [0, 0, 1], [0, 0, 1]]},
            "images": {"a": {"0.2": [6, 8]}},
        }
        data = {"x": rec, "y": {"counts": [10]}}
        self.assertEqual(apply(rows, data, "7"), rows)
        rec["scores"]["7"][1][-1] = 0
        self.assertEqual(apply(rows, data, "7")["x"]["a"], [8, 6, 8])
        self.assertEqual(apply(rows, data, "7", replace=False), rows)

    def test_rival_must_be_as_confident_as_normal_examples(self):
        from normal_parts.site_hide import confident

        scores = [[0.05, 0.05, 0], [0.1, 0.1, 0], [0.89, 0.89, 1], [0.91, 0.91, 1]]
        np.testing.assert_array_equal(confident(scores, 2), [False, True])
        scores[0][-1] = 1
        self.assertFalse(confident(scores, 2).any())
