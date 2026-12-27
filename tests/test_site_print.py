import unittest
from unittest.mock import patch

import numpy as np

from normal_parts.site_print import inspect, select
from normal_parts.site_print_results import apply


class PrintTests(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([[0.4, 0.8, 1, 0, 0], [0.6, 0.9, 0, 1, 1]])
        self.limits = {"0": [0.7, 20, 1], "1": [0.5, 15, 1]}
        self.score = [0.5, 0.6, 1, 0, 0]
        self.ratios = [[1, 2.4, 1], [1, 0.5, 1]]

    def test_stricter_on_unreliable_part_and_independent_of_order(self):
        def choose(r, l):
            return select(self.ref, self.score, r, l, 0, 10)

        self.assertTrue(choose(self.ratios, self.limits))
        self.assertFalse(choose(self.ratios[::-1], self.limits))
        self.assertTrue(
            choose(self.ratios[::-1], {"0": self.limits["1"], "1": self.limits["0"]})
        )
        self.assertTrue(choose([[1, 0, 1], [1, 3.1, 1]], self.limits))

    def test_keep_moved_detail_and_preserve_matching_print(self):
        def choose(score, area):
            return select(self.ref, score, self.ratios, self.limits, area, 10)

        self.assertFalse(choose([0.5, 0.9, 4, 0, 0], 5))
        self.assertTrue(choose(self.score, 5))
        self.assertTrue(choose(self.score, 50))
        self.assertFalse(choose([0.5, 0.9, 1, 0, 0], 50))
        self.assertFalse(choose([0.2, 0.6, 1, 0, 0], 50))

    @patch("normal_parts.site_print.describe", return_value=np.zeros(2))
    @patch("normal_parts.site_print.train_bank")
    @patch("normal_parts.site_print.learn")
    @patch("normal_parts.site_print.predict")
    def test_live_and_replay(self, predict, learn, bank, describe):
        im = np.zeros((20, 20, 3), np.uint8)
        mask = np.arange(400).reshape(20, 20) < 10
        old = ~mask
        learn.return_value.limits = self.limits
        learn.return_value.predict.return_value = self.ratios, mask
        predict.side_effect = [(self.ref, None), (np.array([self.score]), None)]
        self.assertIs(next(inspect([im], [im, im], [im], [old], 42)), mask)
        bank.return_value = None
        self.assertIs(next(inspect([im], [], [im], [old], 42)), old)
        rows = {"group": {"image": [20, 0, 390]}}
        b = {"group": {"keys": ["image"], "scores": [*self.ref, self.score], "n": 2}}
        r = {
            "group": {
                "rotate": {
                    "limits": self.limits,
                    "images": {"image": [20, self.ratios, 9, 10]},
                }
            }
        }
        self.assertEqual(apply(rows, b, r)["group"]["image"], [20, 9, 10])
        b["group"]["keys"] = ["other"]
        with self.assertRaises(ValueError):
            apply(rows, b, r)
