import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.mobile_extent import MobileExtent, choose
from normal_parts.mobile_extent_results import compare


class MobileExtentTests(unittest.TestCase):
    def setUp(self):
        self.scores = [1, -1, 2, [54, 54], 1, 0]

    def test_confident_pair(self):
        self.assertEqual(choose(self.scores), "aligned")
        self.assertIsNone(choose(self.scores, "before"))

    def test_vetoes(self):
        for i, bad in [(0, -0.01), (1, 0.01), (4, 0), (5, 2)]:
            with self.subTest(field=i):
                scores = self.scores.copy()
                scores[i] = bad
                self.assertIsNone(choose(scores))

    def test_thresholds(self):
        held = np.array(
            [[[0, 0, 9], [0, 0, 7], [0, 0, 2]], [[0, 0, 8], [0, 0, 6], [0, 0, 1]]]
        )
        model = MobileExtent.calibrate(None, None, held)
        self.assertEqual((model.weakest, model.spare), (6, 2))
        self.assertEqual(choose([0, 0, 0, [80, 80], 1, 1]), "aligned")

    def test_unsupported_collection(self):
        with patch("normal_parts.mobile_extent.learn_landmarks", return_value=None):
            self.assertIsNone(MobileExtent.learn([], [], 42))

    def test_replay_does_not_choose_best_overlap(self):
        rows = {"a": {"x": [10, 10, 10]}, "b": {"z": [0, 0, 0]}}
        data = {
            "a": {
                "images": {"x": [10, self.scores, {"raw": [9, 10], "aligned": [3, 6]}]}
            }
        }
        out = compare(rows, data, "full")
        self.assertEqual(out["a"]["x"], [10, 3, 6])
        self.assertEqual(out["b"], rows["b"])
        self.assertEqual(rows["a"]["x"], [10, 10, 10])

    def test_replay_rejects_missing_image(self):
        with self.assertRaises(ValueError):
            compare({"a": {"x": [10, 2, 4]}}, {"a": {"images": {}}}, "full")
