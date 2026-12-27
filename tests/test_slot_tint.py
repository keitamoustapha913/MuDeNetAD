import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.slot_tint import Tint, classify
from normal_parts.slot_tint_results import refine


class TintTests(unittest.TestCase):
    def setUp(self):
        self.body = np.zeros((20, 20), bool)
        self.body[5:15, 5:15] = True
        self.stain = np.zeros_like(self.body)
        self.stain[6:9, 8:13] = True

    def test_require_partial_overlap_and_normal_size(self):
        self.assertTrue(classify(self.body, self.stain, 99, 101))
        self.assertFalse(classify(self.body, self.stain, 101, 110))
        self.assertFalse(classify(self.body, self.body, 90, 110))
        self.assertFalse(classify(self.body, ~self.body, 10, 500))
        self.assertFalse(classify(self.body, np.zeros_like(self.body), 1, 100))

    def test_only_shrink_existing_warning(self):
        model = Tint(None, None, 0, 0, 0)
        empty = np.zeros_like(self.body)
        with patch.object(model, "options", return_value={"internal": self.stain}):
            self.assertIs(model.predict(None, empty), empty)
            self.assertIs(model.predict(None, self.body), self.stain)
            smaller = self.stain.copy()
            smaller[6] = False
            self.assertIs(model.predict(None, smaller), smaller)

    def test_replay_does_not_optimize_using_truth(self):
        rows = {"a": {"x": [10, 7, 30]}}
        data = {"a": {"images": {"x": [10, {"internal": [0, 15]}]}}}
        self.assertEqual(refine(rows, data, data)["a"]["x"], [10, 0, 15])
        self.assertEqual(refine(rows, data, data, "before"), rows)
        with self.assertRaises(ValueError):
            refine(rows, data, {})
        data["a"]["images"]["x"][0] = 20
        with self.assertRaises(ValueError):
            refine(rows, data, data)
